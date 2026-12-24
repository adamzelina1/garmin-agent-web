from __future__ import annotations

import json
import logging
import re
import time
from datetime import UTC, date, datetime, timedelta
from typing import Any, Callable

from garminconnect import (
    Garmin,
    GarminConnectAuthenticationError,
    GarminConnectConnectionError,
    GarminConnectNotFoundError,
    GarminConnectTooManyRequestsError,
)

from .config import load_config
from .datatypes import DataType, DEFAULT_TYPES, resolve_types
from .db import Database

logger = logging.getLogger(__name__)

#: garminconnect login strategy that must be skipped. The ``widget+cffi``
#: strategy scrapes an HTML widget page and cannot actually confirm whether
#: Garmin delivered an OTP, so it can falsely report "MFA required" for
#: accounts that have no two-step verification — and during a Cloudflare/429
#: window that false MFA gets shelved and returned as if real, blocking
#: signup. The API-based strategies (mobile/portal) detect genuine MFA
#: reliably, so skipping the widget flow loses nothing for real MFA accounts.
_SKIP_GARMIN_STRATEGIES = ["widget+cffi"]


def _no_interactive_mfa() -> str:
    """Stand-in for garminconnect's MFA prompt on a headless server.

    Interactive console MFA is not supported in the multi-user model — if a
    Garmin login hits MFA, it fails loudly rather than blocking on stdin.
    """
    raise RuntimeError(
        "Garmin MFA is required but this process cannot prompt for it; "
        "temporarily disable two-step verification in Garmin account settings"
    )


_RATE_LIMIT_HINT = re.compile(r"\b429\b|too many requests|cloudflare", re.IGNORECASE)


def _is_rate_limited(exc: BaseException) -> bool:
    """Whether a Garmin error means "stop calling", not "this item is missing".

    The per-day / per-activity loops skip an item that fails, which is right
    for a day with no data but wrong once Garmin starts rate-limiting: every
    remaining call would fail the same way and extend the block, and the sync
    would still be reported as a success with no backoff. A rate-limit error
    therefore ends the sync, so the worker's backoff takes over.
    """
    if isinstance(exc, GarminConnectTooManyRequestsError):
        return True
    return bool(_RATE_LIMIT_HINT.search(str(exc)))


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


#: Widest real UTC offset (UTC+14 / UTC-12); anything beyond is bad data.
_MAX_UTC_OFFSET = timedelta(hours=14)


def _offset_between(local: Any, gmt: Any) -> timedelta | None:
    """UTC offset implied by a local and a GMT timestamp of the same instant.

    Rounded to the nearest 15 minutes (every real zone is a multiple of it);
    None when either value is missing or unparseable, or the gap is no zone.
    """
    try:
        delta = datetime.fromisoformat(str(local)) - datetime.fromisoformat(str(gmt))
    except (TypeError, ValueError):
        return None
    offset = timedelta(minutes=round(delta.total_seconds() / 900) * 15)
    return offset if abs(offset) <= _MAX_UTC_OFFSET else None


def user_utc_offset(db: Database) -> timedelta | None:
    """The account's current UTC offset, read from its own Garmin data.

    The server runs in UTC, but "today" and "is this day finished" are the
    user's calendar, not the server's. Garmin stamps each daily summary with
    both the local and GMT start of the day, so the newest summary gives the
    offset (DST included, as of that day); the newest activity's start times
    are the fallback. None before any data exists (callers then fall back to
    the machine's zone), so it costs no Garmin call.
    """
    for payload in db.latest_metric_payloads("daily_summary", 7):
        offset = _offset_between(
            payload.get("wellnessStartTimeLocal"), payload.get("wellnessStartTimeGmt")
        )
        if offset is not None:
            return offset
    activity = db.latest_activity_payload()
    if activity:
        activity = activity.get("activity") or activity
        return _offset_between(activity.get("startTimeLocal"), activity.get("startTimeGMT"))
    return None


def user_today(offset: timedelta | None) -> date:
    """The user's current calendar date (the machine's when the offset is unknown)."""
    if offset is None:
        return date.today()
    return (datetime.now(UTC) + offset).date()


class _ConnPayloads:
    """The two reads ``user_utc_offset`` makes, over an open app-role
    connection already scoped to one user by RLS — so a request can learn the
    user's date without opening a ``Database``."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def _rows(self, sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        from psycopg.rows import tuple_row

        rows = self._conn.cursor(row_factory=tuple_row).execute(sql, params).fetchall()
        return [r[0] if isinstance(r[0], dict) else json.loads(r[0]) for r in rows]

    def latest_metric_payloads(self, data_type: str, limit: int) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT raw_json FROM metrics WHERE data_type = %s "
            "ORDER BY calendar_date DESC LIMIT %s",
            (data_type, limit),
        )

    def latest_activity_payload(self) -> dict[str, Any] | None:
        rows = self._rows(
            "SELECT raw_json FROM activities ORDER BY activity_id DESC LIMIT 1", ()
        )
        return rows[0] if rows else None


def conn_utc_offset(conn: Any) -> timedelta | None:
    """``user_utc_offset`` over a user-scoped app-role connection (the agent's
    read-only role cannot read the raw payloads the offset comes from)."""
    return user_utc_offset(_ConnPayloads(conn))


def _local_date(moment: datetime, offset: timedelta | None) -> date:
    """The user's calendar date at ``moment`` (the machine's when the offset is
    unknown)."""
    if offset is None:
        return moment.astimezone().date()
    return (moment.astimezone(UTC) + offset).date()


#: Garmin needs a moment to process an upload; a fetch sooner than this after one
#: may still miss some of its data.
_UPLOAD_SETTLE = timedelta(minutes=15)

#: Days re-fetched once a day whatever the uploads say: catches Garmin's own late
#: recalculations and a second device that uploads after the first.
_SWEEP_DAYS = 3

#: Furthest back an upload re-fetches, so one after months offline can't trigger
#: thousands of calls. A watch does not keep all-day data for longer anyway.
_MAX_REFETCH_DAYS = 14

_UPLOAD_SEEN_KEY = "device_upload_seen"
"""sync_state key: the newest device upload the previous sync knew of (UTC ISO)."""

_REFETCH_FROM_KEY = "refetch_from:"
"""sync_state key prefix, per data type: the first day the last captured upload
left unfinished, so the next upload may still change it and every later day."""


def _captured_upload(
    upload: datetime | None, seen: datetime | None, now: datetime
) -> datetime | None:
    """The newest upload a sync starting at ``now`` certainly gets all data of.

    That is the current one, unless Garmin may still be processing it: then the
    one the previous sync saw. None when neither is known to have settled.
    """
    for candidate in (upload, seen):
        if candidate is not None and candidate <= now - _UPLOAD_SETTLE:
            return candidate
    return None


def _stale_dates(
    stored: dict[str, str], *, offset: timedelta | None, today: date,
    upload: datetime | None, refetch_from: date | None, refresh_now: bool,
) -> set[str]:
    """Stored calendar dates (``{date: fetched_at}``) that must be fetched again.

    A day is not complete once it is over, only once the watch has uploaded
    after it. So a copy is stale when an upload came in after it was fetched and
    its day was still unfinished at the upload before that (``refetch_from``).
    The last ``_SWEEP_DAYS`` days are also re-fetched on each new day.
    ``refresh_now`` re-fetches today and yesterday regardless: a sync the user
    asked for, or one that could not learn the upload time.
    """
    oldest = today - timedelta(days=_MAX_REFETCH_DAYS)
    sweep_from = today - timedelta(days=_SWEEP_DAYS)
    unfinished_from = max(refetch_from or sweep_from, oldest)
    stale = set()
    for cal, fetched_at in stored.items():
        day = date.fromisoformat(cal)
        if day < oldest:
            continue
        fetched = datetime.fromisoformat(fetched_at)
        if (
            (refresh_now and day >= today - timedelta(days=1))
            or (sweep_from <= day < today and _local_date(fetched, offset) < today)
            or (
                upload is not None and day >= unfinished_from
                and fetched < upload + _UPLOAD_SETTLE
            )
        ):
            stale.add(cal)
    return stale


_PROFILE_HR_ZONES = "hr_zones"
"""user_profile key for the configured heart-rate zone boundaries."""

_PROFILE_RACE_PREDICTIONS = "race_predictions"
"""user_profile key for the current race-prediction snapshot."""

_PROFILE_GEAR = "gear"
"""user_profile key for the current gear snapshot (bikes, shoes, ...)."""

_PROFILE_POWER_ZONES = "power_zones"
"""user_profile key for the configured cycling power-zone boundaries."""

_PROFILE_DEVICES = "devices"
"""user_profile key for the current device list (+ per-device settings)."""

_PROFILE_FETCHED_KEY = "profile_fetched_on:"
"""sync_state key prefix, per snapshot: the user-local date it was last fetched.

HR/power zones, race predictions, gear and devices change rarely but cost ~11
Garmin calls, so they're refreshed on the first sync of each day only.
"""


class DataFetcher:
    """Authenticated client that fetches daily data of several types."""

    def __init__(
        self,
        email: str,
        password: str,
        tokens_path: str = "",
        *,
        sleep_sec: float = 0.0,
        prompt_mfa: Callable[[], str] | None = None,
        return_on_mfa: bool = False,
    ) -> None:
        self.sleep_sec = max(0.0, sleep_sec)
        self.client = Garmin(
            email=email,
            password=password,
            is_cn=False,
            prompt_mfa=prompt_mfa or _no_interactive_mfa,
            return_on_mfa=return_on_mfa,
        )
        self.client.client.skip_strategies = list(_SKIP_GARMIN_STRATEGIES)
        self.tokens_path = tokens_path or None
        self.logged_in = False

    def _pace(self) -> None:
        """Sleep before an API call so a slow sync throttles request rate.

        ``GARMIN_FETCH_SLEEP_SEC`` is a deliberate pacing knob: on a big
        backfill it spaces every Garmin call apart, which keeps a single
        account (or server IP) well under Garmin's informal rate limits. In
        steady state the incremental sync only fetches the missing frontier, so
        the added delay is small.
        """
        if self.sleep_sec > 0:
            time.sleep(self.sleep_sec)

    def login(self) -> None:
        logger.info("Logging in to Garmin Connect")
        self.client.login(self.tokens_path)
        self.logged_in = True
        logger.info("Logged in")

    def get_token_string(self) -> str:
        """Serialize the current Garmin auth tokens (for encrypted storage)."""
        return self.client.client.dumps()

    def is_authenticated(self) -> bool:
        client = self.client.client
        return bool(
            getattr(client, "di_token", None)
            or getattr(client, "jwt_web", None)
        )

    def _ensure_logged_in(self) -> None:
        if not self.logged_in:
            self.login()

    def last_upload(self, today: date) -> datetime | None:
        """When a device last uploaded to Garmin, or None when unknown.

        The newest of two sources, because the "last used" device need not be
        the one that uploaded last: that device's own upload time, and the
        account's last sync as stamped on today's daily summary.
        """
        self._ensure_logged_in()
        found: list[datetime] = []
        for name, read in (
            ("device", self._device_upload),
            ("daily summary", lambda: self._summary_upload(today)),
        ):
            self._pace()
            try:
                moment = read()
            except Exception as exc:  # noqa: BLE001 - one source is enough
                if _is_rate_limited(exc):
                    raise
                logger.warning("no upload time from the %s: %s", name, exc)
                continue
            if moment is not None:
                found.append(moment)
        return max(found, default=None)

    def _device_upload(self) -> datetime | None:
        millis = (self.client.get_device_last_used() or {}).get("lastUsedDeviceUploadTime")
        return datetime.fromtimestamp(millis / 1000, UTC) if millis else None

    def _summary_upload(self, today: date) -> datetime | None:
        summary = self.client.get_user_summary(today.isoformat()) or {}
        stamp = summary.get("lastSyncTimestampGMT")
        return datetime.fromisoformat(stamp).replace(tzinfo=UTC) if stamp else None

    def fetch(self, data_type: DataType, calendar_date: str) -> dict:
        """Fetch one date for one data type, tagging the fetch time."""
        self._ensure_logged_in()
        self._pace()
        payload = data_type.fetch(self.client, calendar_date)
        if not isinstance(payload, dict):
            payload = {"calendarDate": calendar_date, "value": payload}
        payload.setdefault("calendarDate", calendar_date)
        payload["fetched_at"] = _now_iso()
        return payload

    def fetch_activities(self, start: date, end: date, db: Database) -> dict[str, int]:
        """Bring the stored activities in [start, end] in line with Garmin's list.

        - New activity: the per-activity detail payload is fetched before the
          summary is stored. If the details fetch fails, the activity is
          skipped entirely (no summary-only row), so every stored activity
          always carries both the summary and its details.
        - Known activity: the list already carries its current summary, so a
          changed one (renamed, sport type changed, training effect
          recalculated by Garmin) is re-stored at no extra API cost and gets
          re-parsed. Its details, weather and splits are kept.
        - Deleted on Garmin: a stored activity that started strictly inside the
          window but is no longer listed is removed with its projections. The
          window's two edge days are left alone (Garmin's date filter and our
          local start date may disagree there), and an empty list is never
          trusted for deletions, so a glitchy response can't wipe a week.

        Returns {"new", "updated", "deleted"} counts.
        """
        self._ensure_logged_in()
        self._pace()
        summaries = self.client.get_activities_by_date(
            start.isoformat(), end.isoformat()
        ) or []
        stored = db.stored_activity_ids()
        listed: set[int] = set()
        for item in summaries:
            activity_id = (item.get("activity") or item).get("activityId")
            if activity_id is not None:
                listed.add(activity_id)
        known = db.activity_payloads(sorted(listed & stored))
        fetched = updated = 0
        for item in summaries:
            activity = item.get("activity") or item
            activity_id = activity.get("activityId")
            if activity_id is None:
                logger.warning("Activity without activityId, skipping: %s", item)
                continue
            if activity_id in stored:
                previous = known.get(activity_id)
                if previous is not None:
                    previous = dict(previous)
                    previous.pop("fetched_at", None)
                    if previous != item:
                        payload = dict(item)
                        payload["fetched_at"] = _now_iso()
                        db.upsert_activity(payload)
                        updated += 1
                        logger.info(
                            "Updated activity %s (%s): changed on Garmin",
                            activity_id, activity.get("activityName"),
                        )
                continue
            try:
                self._pace()
                details = self.client.get_activity_details(activity_id)
            except Exception as exc:
                if _is_rate_limited(exc):
                    raise
                logger.exception(
                    "Failed to fetch details for activity %s, skipping", activity_id
                )
                continue
            payload = dict(item)
            payload["fetched_at"] = _now_iso()
            db.upsert_activity(payload)
            db.set_activity_details(activity_id, details, _now_iso())
            self._fetch_activity_weather(activity_id, db)
            self._fetch_activity_splits(activity_id, db)
            stored.add(activity_id)
            fetched += 1
            logger.info(
                "Stored activity %s (%s, %s) with details",
                activity_id, activity.get("activityName"), activity.get("startTimeLocal"),
            )
        deleted = 0
        if listed:
            gone = db.activity_ids_started_between(
                start.isoformat(), end.isoformat()
            ) - listed
            for activity_id in sorted(gone):
                db.delete_activity(activity_id)
                deleted += 1
                logger.info("Removed activity %s: deleted on Garmin", activity_id)
        return {"new": fetched, "updated": updated, "deleted": deleted}

    def _fetch_activity_weather(self, activity_id: int, db: Database) -> bool:
        """Best-effort: fetch and store one activity's observed weather.

        Weather is an enrichment, not part of the atomic summary+details store:
        a failure only logs a warning and leaves the activity without weather
        (it can be backfilled later). Returns True when weather was stored.
        """
        try:
            self._pace()
            weather = self.client.get_activity_weather(str(activity_id))
        except Exception as exc:
            if _is_rate_limited(exc):
                raise
            logger.debug(
                "No weather for activity %s (will backfill later)", activity_id
            )
            return False
        if not isinstance(weather, dict):
            return False
        db.set_activity_weather(activity_id, weather, _now_iso())
        return True

    def backfill_activity_weather(self, db: Database) -> int:
        """Fetch weather for every activity that still lacks it.

        Returns the number of activities whose weather was newly stored.
        """
        self._ensure_logged_in()
        missing = db.activities_missing_weather()
        fetched = 0
        for activity_id in missing:
            if self._fetch_activity_weather(activity_id, db):
                fetched += 1
                logger.info("Backfilled weather for activity %s", activity_id)
        return fetched

    def fetch_profile(self, db: Database) -> bool:
        """Fetch the configured heart-rate zones and store them raw.

        HR zone boundaries are a device/user profile setting, not per-date
        data, so this is a single no-arg call stored under the fixed
        ``user_profile`` key ``hr_zones`` (overwriting the previous snapshot).
        Returns True when a payload was stored.
        """
        self._ensure_logged_in()
        self._pace()
        payload = self.client.get_heart_rate_zones()
        if payload is None:
            logger.warning("get_heart_rate_zones returned nothing; skipping")
            return False
        db.upsert_profile(_PROFILE_HR_ZONES, json.dumps(payload), _now_iso())
        logger.info("Stored heart-rate zone profile (%d sport(s))", len(payload))
        return True

    def fetch_race_predictions(self, db: Database) -> bool:
        """Fetch the current race-prediction snapshot and store it raw.

        Race predictions are a current-fitness snapshot (like HR zones), so this
        is a single no-arg call stored under the fixed ``user_profile`` key
        ``race_predictions`` (overwriting the previous snapshot). Returns True
        when a payload was stored.
        """
        self._ensure_logged_in()
        self._pace()
        payload = self.client.get_race_predictions()
        if payload is None:
            logger.warning("get_race_predictions returned nothing; skipping")
            return False
        db.upsert_profile(_PROFILE_RACE_PREDICTIONS, json.dumps(payload), _now_iso())
        logger.info(
            "Stored race predictions (as of %s)", payload.get("calendarDate")
        )
        return True

    def fetch_gear(self, db: Database) -> bool:
        """Fetch the current gear snapshot (bikes, shoes, ...) and store it raw.

        Gear is a current "what's in your garage" snapshot (like HR zones), so
        this is stored under the fixed ``user_profile`` key ``gear`` (overwriting
        the previous snapshot). The gear *list* only carries identity fields
        (type/make/model/name/status) and its service distance — the actual
        cumulative stats (total distance, max speed, max power, activity count,
        last activity date) live on the per-gear stats endpoint, so each item is
        merged with ``get_gear_stats(uuid)`` before storing. A failing stats
        call degrades to the list fields only. Returns True when a payload was
        stored.
        """
        self._ensure_logged_in()
        self._pace()
        device = self.client.get_device_last_used()
        profile_number = (
            device.get("userProfileNumber") if isinstance(device, dict) else None
        )
        if not profile_number:
            logger.warning(
                "no userProfileNumber from get_device_last_used; skipping gear"
            )
            return False
        self._pace()
        payload = self.client.get_gear(profile_number)
        if not payload:
            logger.warning("get_gear returned nothing; skipping")
            return False
        items = (
            payload.get("gearList") or payload
            if isinstance(payload, dict)
            else payload
        )
        if not isinstance(items, list):
            logger.warning("unexpected gear payload; skipping")
            return False
        merged = []
        for item in items:
            if not isinstance(item, dict):
                merged.append(item)
                continue
            entry = dict(item)
            gear_uuid = entry.get("uuid")
            if gear_uuid:
                try:
                    self._pace()
                    stats = self.client.get_gear_stats(gear_uuid)
                    if isinstance(stats, dict):
                        entry.update(stats)
                except Exception as exc:
                    if _is_rate_limited(exc):
                        raise
                    logger.warning(
                        "gear stats failed for %s; keeping list fields",
                        gear_uuid,
                    )
            merged.append(entry)
        db.upsert_profile(_PROFILE_GEAR, json.dumps(merged), _now_iso())
        logger.info("Stored gear snapshot (%d item(s))", len(merged))
        return True

    def fetch_power_zones(self, db: Database) -> bool:
        """Fetch the configured power zones and store them raw.

        Power zones are a device/profile setting (like HR zones): a single
        no-arg call stored under the fixed ``user_profile`` key ``power_zones``
        (overwriting the previous snapshot). Returns True when a payload was
        stored.
        """
        self._ensure_logged_in()
        self._pace()
        payload = self.client.get_power_zones()
        if not payload:
            logger.warning("get_power_zones returned nothing; skipping")
            return False
        db.upsert_profile(_PROFILE_POWER_ZONES, json.dumps(payload), _now_iso())
        logger.info(
            "Stored power-zone profile (%d sport(s))",
            len(payload) if isinstance(payload, list) else 1,
        )
        return True

    def fetch_devices(self, db: Database) -> bool:
        """Fetch the current device list and store it raw.

        Only the identity info is kept (model name) — enough for the agent to
        say what the user records on, without the per-device
        ``get_device_settings`` calls (which would add N more Garmin requests
        per sync). Stored under the fixed ``user_profile`` key ``devices``
        (overwriting the previous snapshot). Returns True when a payload was
        stored.
        """
        self._ensure_logged_in()
        self._pace()
        devices = self.client.get_devices()
        if not isinstance(devices, list) or not devices:
            logger.warning("get_devices returned nothing; skipping")
            return False
        merged: list[dict[str, Any]] = []
        for device in devices:
            if isinstance(device, dict):
                merged.append(dict(device))
        db.upsert_profile(_PROFILE_DEVICES, json.dumps(merged), _now_iso())
        logger.info("Stored device snapshot (%d device(s))", len(merged))
        return True

    def refresh_profile(
        self, db: Database, today: date, refreshed: list[str], *, force: bool = False
    ) -> None:
        """Fetch each profile snapshot not yet fetched on ``today`` (all of them
        with ``force``), adding the ones stored to ``refreshed``.

        The snapshots are independent extras: one that fails keeps its previous
        copy and is tried again on the next sync, without holding up the others
        or the sync. One Garmin has nothing for (404) is done for the day. Only
        a rate limit or a rejected login is raised, as every later call would
        fail the same way.
        """
        for name, fetch in (
            (_PROFILE_HR_ZONES, self.fetch_profile),
            (_PROFILE_RACE_PREDICTIONS, self.fetch_race_predictions),
            (_PROFILE_GEAR, self.fetch_gear),
            (_PROFILE_POWER_ZONES, self.fetch_power_zones),
            (_PROFILE_DEVICES, self.fetch_devices),
        ):
            key = _PROFILE_FETCHED_KEY + name
            if not force and db.get_state(key) == today.isoformat():
                continue
            try:
                if fetch(db):
                    refreshed.append(name)
            except GarminConnectNotFoundError:
                logger.info("Garmin has no %s for this account", name)
            except Exception as exc:
                if isinstance(exc, GarminConnectAuthenticationError) or _is_rate_limited(exc):
                    raise
                logger.warning("couldn't fetch %s, retrying next sync: %s", name, exc)
                continue
            db.set_state(key, today.isoformat())

    def _fetch_activity_splits(self, activity_id: int, db: Database) -> bool:
        """Best-effort: fetch and store one activity's splits payload.

        Splits are an enrichment (like weather): a failure only logs a debug
        line and leaves the activity without splits (it can be backfilled
        later). Returns True when splits were stored.
        """
        try:
            self._pace()
            splits = self.client.get_activity_splits(str(activity_id))
        except Exception as exc:
            if _is_rate_limited(exc):
                raise
            logger.debug("No splits for activity %s (will backfill later)", activity_id)
            return False
        if not isinstance(splits, dict):
            return False
        db.set_activity_splits(activity_id, splits, _now_iso())
        return True

    def backfill_activity_splits(self, db: Database) -> int:
        """Fetch splits for every activity that still lacks them.

        Returns the number of activities whose splits were newly stored.
        """
        self._ensure_logged_in()
        missing = db.activities_missing_splits()
        fetched = 0
        for activity_id in missing:
            if self._fetch_activity_splits(activity_id, db):
                fetched += 1
                logger.info("Backfilled splits for activity %s", activity_id)
        return fetched

    def has_day_data(self, day: date) -> bool:
        """Whether the account recorded anything on ``day`` (one daily-summary call).

        Pre-history days come back with ``includesWellnessData`` false and no
        steps; Garmin may also answer an empty body or a 404. Any other error
        (rate limit, network) propagates so a failed probe is never mistaken
        for an empty day.
        """
        self._ensure_logged_in()
        self._pace()
        try:
            payload = self.client.get_user_summary(day.isoformat())
        except GarminConnectConnectionError as exc:
            if "No data received" in str(exc) or "404" in str(exc):
                return False
            raise
        return isinstance(payload, dict) and bool(
            payload.get("includesWellnessData")
            or payload.get("includesActivityData")
            or payload.get("totalSteps")
        )

    def oldest_activity_date(self) -> date | None:
        """Local start date of the account's first activity (two API calls)."""
        self._ensure_logged_in()
        self._pace()
        total = self.client.count_activities()
        if not total:
            return None
        self._pace()
        items = self.client.get_activities(start=int(total) - 1, limit=1)
        if not isinstance(items, list) or not items:
            return None
        started = str(items[0].get("startTimeLocal") or "")[:10]
        return date.fromisoformat(started) if started else None

    def fetch_range(
        self, data_type: DataType, start: date, end: date, db: Database,
        refetch: set[str],
    ) -> tuple[int, list[date]]:
        """Fetch one data type across [start, end], skipping stored dates.

        Stored dates are skipped unless their copy is stale (in ``refetch``, see
        ``_stale_dates``); those are fetched again and overwritten. Returns the
        count of dates fetched and the stale dates that failed, whose old copy
        is kept. A day that fails is logged and skipped; a rate-limit error ends
        the sync instead (see ``_is_rate_limited``).
        """
        stored = db.stored_dates(data_type.name)
        fetched = 0
        failed: list[date] = []
        day = start
        while day <= end:
            day_str = day.isoformat()
            already = day_str in stored
            if already and day_str not in refetch:
                logger.debug("Skipping %s %s (already stored)", data_type.name, day_str)
                day += timedelta(days=1)
                continue
            try:
                payload = self.fetch(data_type, day_str)
                db.upsert_metric(data_type.name, payload)
                stored.add(day_str)
                fetched += 1
                logger.info(
                    "%s %s for %s",
                    "Refetched" if already else "Fetched",
                    data_type.name, day_str,
                )
            except Exception as exc:
                if _is_rate_limited(exc):
                    raise
                logger.exception("Failed to fetch %s for %s", data_type.name, day_str)
                if already:
                    failed.append(day)
            day += timedelta(days=1)
        return fetched, failed


def refresh_weather_forecast(db: Database, lat: float, lon: float) -> int:
    """Fetch the next 16 days of daily weather, with today and tomorrow hour by
    hour, and store it for one user.

    Called once per sync so the forecast on the Today and Plan tabs only
    changes when a sync runs (it never hits Open-Meteo on a page view). The
    stored rows are replaced wholesale. Returns the number of rows written, or
    0 when no forecast could be produced (e.g. a location was not configured),
    leaving any previously stored rows untouched.
    """
    from .ask import Weather

    weather = Weather(default_lat=lat, default_lon=lon)
    try:
        data = weather.query(today=user_today(user_utc_offset(db)), hourly_days=2)
    except ValueError:
        return 0
    rows: list[dict[str, Any]] = []
    hours: list[dict[str, Any]] = []
    for day in data.get("days", []):
        rows.append(
            {
                "calendar_date": day.get("date"),
                "temp_max_c": day.get("temp_max_c"),
                "temp_min_c": day.get("temp_min_c"),
                "precip_mm": day.get("precip_mm"),
                "wind_max_kmh": day.get("wind_max_kmh"),
                "condition_code": day.get("condition_code"),
                "source": data.get("source", "forecast"),
                "fetched_at": _now_iso(),
            }
        )
        hourly = day.get("hourly") or {"columns": [], "rows": []}
        for values in hourly["rows"]:
            hour = dict(zip(hourly["columns"], values))
            is_day = hour.get("is_day")
            hours.append(
                {
                    "calendar_date": day["date"],
                    "hour": int(hour["time"][:2]),
                    "temp_c": hour.get("temp_c"),
                    "precip_chance_pct": hour.get("precip_chance_pct"),
                    "wind_kmh": hour.get("wind_kmh"),
                    "condition_code": hour.get("condition_code"),
                    "is_day": None if is_day is None else bool(is_day),
                }
            )
    return db.replace_weather_forecast(rows, hours)


def _parse_stored(
    db: Database, types: list[DataType], counts: dict[str, int],
    refreshed: list[str], *, today: date, include_activities: bool,
    include_profile: bool, full_reparse: bool,
) -> None:
    """Parse the raw rows stored since the last pass and rebuild the derived
    metrics, adding the row counts to ``counts``. Profile tables are rebuilt only
    when a snapshot was ``refreshed`` (or on a full re-parse)."""
    from .parser import (
        build_activity_details,
        build_activity_splits,
        build_activity_summaries,
        build_activity_weather,
        build_daily_rows,
        build_devices,
        build_gear,
        build_hr_zones,
        build_power_zones,
        build_race_predictions,
    )

    parsed = build_daily_rows(db, [t.name for t in types], force=full_reparse)
    logger.info(
        "parsed %d date/type rows into daily_metrics (%s).",
        sum(parsed.values()), ", ".join(parsed) or "none",
    )
    if include_activities:
        act_parsed = build_activity_summaries(db, force=full_reparse)
        detail_parsed = build_activity_details(db, force=full_reparse)
        weather_parsed = build_activity_weather(db, force=full_reparse)
        splits_parsed = build_activity_splits(db, force=full_reparse)
        logger.info(
            "parsed %d activities into activity_summaries (+ %d detail "
            "series, %d with weather, %d with splits) across %.0f ticks.",
            act_parsed.get("activities", 0),
            detail_parsed.get("activities", 0),
            weather_parsed.get("activities", 0),
            splits_parsed.get("activities", 0),
            detail_parsed.get("series", 0),
        )
    if refreshed or (include_profile and full_reparse):
        zone_parsed = build_hr_zones(db)
        counts["hr_zones"] = zone_parsed.get("hr_zones", 0)
        race_parsed = build_race_predictions(db)
        counts["race_predictions"] = race_parsed.get("race_predictions", 0)
        gear_parsed = build_gear(db)
        counts["gear"] = gear_parsed.get("gear", 0)
        power_parsed = build_power_zones(db)
        counts["power_zones"] = power_parsed.get("power_zones", 0)
        device_parsed = build_devices(db)
        counts["devices"] = device_parsed.get("devices", 0)
        logger.info(
            "parsed %d sport(s) into hr_zones, %d row(s) into "
            "race_predictions, %d item(s) into gear, %d sport(s) into "
            "power_zones, and %d device(s) into devices.",
            zone_parsed.get("hr_zones", 0),
            race_parsed.get("race_predictions", 0),
            gear_parsed.get("gear", 0),
            power_parsed.get("power_zones", 0),
            device_parsed.get("devices", 0),
        )
    # Derived daily metrics (ACWR, running ACWR, gait drift, ...) are
    # recomputed from the now-parsed tables once per sync and stored
    # for the AI agent.
    from .derived import build_derived

    derived = build_derived(db, today=today)
    counts.update(derived)
    logger.info(
        "rebuilt derived metrics: acwr %s, run_acwr %s, %s rows",
        derived.get("acwr", 0),
        derived.get("running_acwr", 0),
        derived.get("derived", 0),
    )


def sync_data(
    *,
    config: dict[str, Any],
    db: Database,
    fetcher: DataFetcher,
    types: list[DataType] | None = None,
    start: date | None = None,
    end: date | None = None,
    include_activities: bool = True,
    include_profile: bool = True,
    refresh_profile: bool = False,
    parse: bool = True,
    full_reparse: bool = False,
    uploads_only: bool = False,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, int]:
    """Incremental sync of one or more data types from Garmin into Postgres.

    Runs for the one account ``db`` is bound to (RLS scopes all writes), with
    ``fetcher`` logged in as that account's Garmin user and ``config`` the
    server config with the account's own start date / excluded types (see
    ``SyncManager.sync_user``, the only caller). For
    each type, fetches every missing date from the resolved start date to
    ``end`` (default: the user's today, see ``user_utc_offset``). If
    ``include_activities`` (default True), also syncs activities for the
    rolling window (new, edited and deleted ones). If ``include_profile``
    (default True), refreshes the profile snapshots (HR/power zones, race
    predictions, gear, devices) on the first sync of the user's day only, each
    on its own (see ``DataFetcher.refresh_profile``); ``refresh_profile``
    forces it. After fetching, the newly stored raw metrics are parsed into ``daily_metrics`` (unless ``parse`` is False), also
    when the fetching was cut short; its error is raised after that.
    Stored days are fetched again when a device has uploaded since (see
    ``_stale_dates``). Today and yesterday are fetched again on every sync
    unless ``uploads_only`` is set, as the scheduled syncs do: without a new
    upload there is nothing new to get, so those cost two calls, not one per type.
    Returns {type_name: dates_fetched} plus optional {"activities": count},
    {"activities_updated"/"activities_deleted": count} and the profile row
    counts when they were re-parsed.

    ``full_reparse`` (default False) forces every stored row to be re-parsed
    from raw, ignoring the incremental ``parsed_at`` markers — useful after a
    parser bug fix to rebuild the typed tables.

    ``progress`` is called with (what, step, steps) as each data type, the
    activities and the final parse begin.

    """
    offset = user_utc_offset(db)
    today = user_today(offset)
    end = end or today
    freeze_days = config["activity_freeze_days"]
    configured_start = (
        date.fromisoformat(config["start_date"]) if config["start_date"] else None
    )

    counts: dict[str, int] = {}
    selected_types = types or _configured_types(config)
    #: Profile snapshots newly stored by this sync.
    refreshed: list[str] = []
    #: What ended the fetching early (a rate limit, usually).
    stopped: Exception | None = None
    steps = len(selected_types) + 2   # + activities, parsing

    def report(what: str, step: int) -> None:
        if progress is not None:
            progress(what, step, steps)

    try:
        fetcher.login()
        try:
            now = datetime.now(UTC)
            upload = fetcher.last_upload(today)
            seen = db.get_state(_UPLOAD_SEEN_KEY)
            captured = _captured_upload(
                upload, datetime.fromisoformat(seen) if seen else None, now
            )
            logger.info("last device upload: %s (captured up to: %s)", upload, captured)
            for step, data_type in enumerate(selected_types, 1):
                report(data_type.name.replace("_", " "), step)
                refetch_key = _REFETCH_FROM_KEY + data_type.name
                refetch_from = db.get_state(refetch_key)
                stale = _stale_dates(
                    db.stored_fetches(data_type.name), offset=offset, today=today,
                    upload=upload,
                    refetch_from=date.fromisoformat(refetch_from) if refetch_from else None,
                    refresh_now=not uploads_only or upload is None,
                )
                # Resumes from the oldest stale day.
                sync_start = _resolve_start_date(
                    db, data_type.name, configured_start, stale, today
                )
                dates, failed = fetcher.fetch_range(data_type, sync_start, end, db, stale)
                # Everything before the captured upload's day is now complete, except
                # days that failed or lie outside an explicit range: those keep the
                # marker back, so the next sync tries them again.
                if captured is not None:
                    missed = failed + [
                        d for d in map(date.fromisoformat, stale) if not sync_start <= d <= end
                    ]
                    db.set_state(
                        refetch_key, min([_local_date(captured, offset), *missed]).isoformat()
                    )
                counts[data_type.name] = dates
                logger.info(
                    "synced %s: fetched %d missing dates (%s to %s)",
                    data_type.name, dates, sync_start, end,
                )
            if upload is not None:
                db.set_state(_UPLOAD_SEEN_KEY, upload.isoformat())
            if include_activities:
                report("activities", steps - 1)
                act_start = _resolve_activity_start(db, configured_start, freeze_days, end)
                synced = fetcher.fetch_activities(act_start, end, db)
                counts["activities"] = synced["new"]
                if synced["updated"]:
                    counts["activities_updated"] = synced["updated"]
                if synced["deleted"]:
                    counts["activities_deleted"] = synced["deleted"]
                mark_activities_finalized(db, end, freeze_days, act_start)
                logger.info(
                    "synced activities: %d new, %d updated, %d deleted (%s to %s)",
                    synced["new"], synced["updated"], synced["deleted"], act_start, end,
                )
                weather_count = fetcher.backfill_activity_weather(db)
                if weather_count:
                    logger.info("backfilled weather for %d activity(ies)", weather_count)
                splits_count = fetcher.backfill_activity_splits(db)
                if splits_count:
                    logger.info("backfilled splits for %d activity(ies)", splits_count)
            if include_profile:
                fetcher.refresh_profile(db, today, refreshed, force=refresh_profile)
                logger.info("synced user profile: %s", ", ".join(refreshed) or "nothing new")
        except Exception as exc:  # noqa: BLE001 - re-raised once the data is parsed
            logger.warning("fetching stopped early, parsing what is stored: %s", exc)
            stopped = exc
        if parse:
            report("processing", steps)
            try:
                _parse_stored(
                    db, selected_types, counts, refreshed, today=today,
                    include_activities=include_activities,
                    include_profile=include_profile, full_reparse=full_reparse,
                )
            except Exception:
                if stopped is None:
                    raise
                logger.exception("parsing after the interrupted fetch failed too")
        if stopped is not None:
            raise stopped
        if types is None and start is None:
            # Config-driven full sync only: apply the account's start-date and
            # exclusion choices to already-stored data, so changing them in the
            # config actually removes rows (not just stops future collection).
            # An explicit --range fetch passes start/end and is left alone.
            from .datatypes import DAILY_TYPES

            enabled = {t.name for t in selected_types}
            excluded = [n for n in DAILY_TYPES if n not in enabled]
            # Raw rows of types no longer in the registry (e.g. a retired
            # fetcher) are never synced again, so they're pruned the same way.
            excluded += sorted(db.stored_types() - set(DAILY_TYPES))
            if configured_start:
                pruned = db.prune_dates_before(configured_start.isoformat())
                if pruned:
                    logger.info(
                        "pruned %d row(s) before configured start date %s",
                        pruned, configured_start,
                    )
            if excluded:
                deleted = db.prune_excluded_types(excluded, enabled)
                logger.info(
                    "pruned excluded type(s): deleted %d raw row(s) for %s",
                    deleted, ", ".join(excluded),
                )
    finally:
        db.close()
    return counts


def _configured_types(config: dict[str, str]) -> list[DataType]:
    """Resolve the data-type set for a sync.

    All registered types are used, minus the per-account exclusion list that
    the server passes through ``config["excluded_data_types"]`` (there is no
    server-level env default). Unknown names are logged and skipped so a
    misconfigured exclusion list doesn't silently disable the sync.
    """
    excluded = {
        n.strip()
        for n in (config.get("excluded_data_types") or "").split(",")
        if n.strip()
    }

    resolved = [
        data_type
        for data_type in DEFAULT_TYPES
        if data_type.name not in excluded
    ]
    return resolved or list(DEFAULT_TYPES)


_ACTIVITY_FINALIZED_KEY = "activities_last_finalized"
"""sync_state key for the newest activity date considered settled.

Set to ``end - freeze_days`` after each successful activity sync. The next run
re-scans from the day after it, so the freeze buffer catches late/retroactive
uploads, and after downtime longer than the buffer the run resumes where the
last one stopped instead of leaving the days in between unscanned.
"""

_ACTIVITY_BACKFILLED_KEY = "activities_backfilled_from"
"""sync_state key for the earliest date activities were listed from.

Kept apart from the finalized marker: a configured start date earlier than
this means the account's start date was moved back, so one run re-backfills
from it. (Pinning the finalized marker to the start date instead made every
other sync re-list the whole history, since the marker moved forward again on
the next run and the start date was then earlier than it.)
"""


def _resolve_activity_start(
    db: Database, configured_start: date | None, freeze_days: int, end: date
) -> date:
    """Earliest date to re-scan activities for a run.

    A ``configured_start`` earlier than everything listed so far (first run,
    or the start date was moved back) backfills from it once. Otherwise the
    run re-scans the rolling window: the freeze buffer, or from the day after
    the finalized marker when that is earlier (the server was down).
    """
    if configured_start:
        backfilled = db.get_state(_ACTIVITY_BACKFILLED_KEY)
        if backfilled is None or configured_start < date.fromisoformat(backfilled):
            return configured_start
    finalized = db.get_state(_ACTIVITY_FINALIZED_KEY)
    return _rolling_start(
        end, freeze_days, date.fromisoformat(finalized) if finalized else None
    )


def _rolling_start(end: date, freeze_days: int, finalized: date | None) -> date:
    """Rolling window start: the freeze buffer, or the day after ``finalized``
    when that is earlier. A zero buffer still re-scans today."""
    start = end - timedelta(days=max(freeze_days, 1) - 1)
    if finalized is not None:
        start = min(start, finalized + timedelta(days=1))
    return start


def mark_activities_finalized(
    db: Database, end: date, freeze_days: int, effective_start: date | None = None
) -> None:
    """After a successful activity sync, record what it covered.

    Everything older than the freeze buffer is marked settled, and
    ``effective_start`` (the start actually listed this run) extends the
    backfilled range when it reaches further back than before.
    """
    if effective_start is not None:
        backfilled = db.get_state(_ACTIVITY_BACKFILLED_KEY)
        if backfilled is None or effective_start < date.fromisoformat(backfilled):
            db.set_state(_ACTIVITY_BACKFILLED_KEY, effective_start.isoformat())
    if freeze_days <= 0:
        return
    db.set_state(_ACTIVITY_FINALIZED_KEY, (end - timedelta(days=freeze_days)).isoformat())


def _resolve_start_date(
    db: Database, data_type: str, configured_start: date | None,
    stale: set[str] | None = None,
    today: date | None = None,
) -> date:
    """Earliest date to sync for a type: config > oldest stale > max + 1 > today."""
    if configured_start:
        return configured_start
    if stale:
        return min(date.fromisoformat(d) for d in stale)
    max_stored = db.max_calendar_date(data_type)
    if max_stored:
        return date.fromisoformat(max_stored) + timedelta(days=1)
    return today or date.today()


#: Day offsets checked back from a probe point: a week, every other day, so a
#: few days off the wrist don't read as "no history". Stops at the first hit.
_PROBE_WINDOW = (0, 2, 4, 6)


def detect_history_start(
    fetcher: DataFetcher, today: date | None = None, *, max_years: int = 20,
) -> date | None:
    """Earliest day of the account's Garmin history, found by probing the API.

    Anchors on the first activity (cheap and exact), then gallops back from
    the earliest known-good day in doubling steps, probing one daily summary
    per point. A probe that finds a week of nothing is not trusted on its own:
    two points further back are checked too, so a months-long break in wearing
    the watch is skipped rather than taken as the start. Once the gap is
    confirmed, a binary search narrows the boundary to a week and a day-by-day
    scan pins the first day. Roughly 30-60 Garmin calls for years of history.
    Returns None when the account has no data at all.
    """
    today = today or date.today()
    floor = today - timedelta(days=365 * max_years)

    def window_hit(point: date) -> date | None:
        for offset in _PROBE_WINDOW:
            day = point - timedelta(days=offset)
            if day < floor:
                break
            if fetcher.has_day_data(day):
                return day
        return None

    # Earliest day known to hold data: the first activity, else the most
    # recent data found galloping back from today.
    known = fetcher.oldest_activity_date()
    if known is None:
        point, step = today, 7
        while point >= floor and known is None:
            known = window_hit(point)
            point -= timedelta(days=step)
            step *= 2
        if known is None:
            return None

    step = 30
    while True:
        gap = max(known - timedelta(days=step), floor)
        hit = window_hit(gap)
        if hit is None:
            # Confirm the gap further back before treating it as the start.
            for mult in (2, 4):
                far = known - timedelta(days=step * mult)
                if far < floor:
                    break
                hit = window_hit(far)
                if hit:
                    break
            if hit is None:
                break
        if hit >= known:  # pinned against the floor
            return known
        known = hit
        step *= 2

    # Boundary is in (gap, known]: binary search down to a week, then scan.
    lo, hi = gap, known
    while (hi - lo).days > 2 * len(_PROBE_WINDOW):
        mid = lo + timedelta(days=(hi - lo).days // 2)
        hit = window_hit(mid)
        if hit and hit > lo:
            hi = hit
        else:
            lo = mid
    day = lo + timedelta(days=1)
    while day < hi:
        if fetcher.has_day_data(day):
            return day
        day += timedelta(days=1)
    return hi


def main() -> None:
    import argparse

    options = ", ".join(
        sorted(d.name for d in DEFAULT_TYPES)
        + ["activities", "profile", "race_predictions", "gear"]
    )
    parser = argparse.ArgumentParser(
        description="Fetch daily Garmin Connect data into Postgres for the "
        "GARMIN_LOCAL_USER_ID account, with its stored Garmin login. By default "
        "incrementally syncs all registered data types and activities "
        "(backfill from the account's start date to today, skipping stored data)."
    )
    parser.add_argument(
        "--type", dest="types", action="append", metavar="NAME",
        help=f"Data type to sync (repeatable). Options: {options}",
    )
    parser.add_argument(
        "--range", nargs=2, metavar=("START", "END"), type=date.fromisoformat,
        help="Fetch an explicit date range START END (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--list-types", action="store_true", help="List available data types and exit",
    )
    parser.add_argument(
        "--parse", dest="parse_types", action="store", nargs="*", metavar="NAME",
        help="Parse stored raw metrics into daily_metrics (optional names; "
        "default: all parseable types). Incremental: only rows whose raw "
        "payload changed since last parse; combine with --full for a rebuild.",
    )
    parser.add_argument(
        "--full", action="store_true",
        help="With --parse: force a full re-parse of every stored row, "
        "ignoring incremental change markers.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    if args.list_types:
        print("Available data types:")
        for data_type in DEFAULT_TYPES:
            print(f"  {data_type.name}")
        print("  activities")
        print("  profile (hr_zones + race_predictions + gear)")
        return

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.parse_types is not None:
        from .parser import (
            PARSERS,
            build_activity_details,
            build_activity_splits,
            build_activity_summaries,
            build_activity_weather,
            build_daily_rows,
            build_devices,
            build_gear,
            build_hr_zones,
            build_power_zones,
            build_race_predictions,
        )

        names = [t.strip().lower() for t in args.parse_types]
        want_activities = "activities" in names or "activity" in names
        want_weather = "weather" in names
        want_profile = (
            "profile" in names or "hr_zones" in names
            or "race_predictions" in names or "gear" in names
        )
        day_names = [
            n for n in names
            if n not in (
                "activities", "activity", "profile", "hr_zones",
                "race_predictions", "gear", "weather",
            )
        ]
        unknown = [n for n in day_names if n not in PARSERS]
        options = ", ".join(
            sorted(PARSERS) + ["activities", "profile", "gear", "weather"]
        )
        if unknown:
            parser.error(
                f"Unknown parse type(s): {', '.join(unknown)}. Options: {options}"
            )
        cfg = load_config()
        db = Database.from_url(cfg["db_url"], user_id=cfg["local_user_id"])
        try:
            counts: dict[str, int] = {}
            force = args.full
            if want_activities or not names:
                counts.update(build_activity_summaries(db, force=force))
            if want_activities or not names:
                counts.update(build_activity_details(db, force=force))
            if want_weather or want_activities or not names:
                counts.update(build_activity_weather(db, force=force))
            if want_activities or not names:
                counts.update(build_activity_splits(db, force=force))
            if want_profile or not names:
                counts.update(build_hr_zones(db))
            if want_profile or not names:
                counts.update(build_race_predictions(db))
            if want_profile or not names:
                counts.update(build_gear(db))
            if want_profile or not names:
                counts.update(build_power_zones(db))
            if want_profile or not names:
                counts.update(build_devices(db))
            counts.update(build_daily_rows(db, day_names or None, force=force))
            from .derived import build_derived
            counts.update(build_derived(db, today=user_today(user_utc_offset(db))))
        finally:
            db.close()
        total = sum(counts.values())
        logger.info("Parsed %d rows (%s).", total, ", ".join(counts) or "none")
        return

    arg_types = [t.strip().lower() for t in (args.types or [])]
    want_activities = "activities" in arg_types
    want_profile = (
        "profile" in arg_types or "hr_zones" in arg_types
        or "race_predictions" in arg_types or "gear" in arg_types
    )
    type_names = [
        t for t in arg_types
        if t not in ("activities", "profile", "hr_zones", "race_predictions", "gear")
    ]
    # None (no explicit --type) -> sync_data applies _configured_types, which
    # honours the per-account exclusion list from config. Passing the full
    # default list here would bypass the exclusion config.
    types = resolve_types(type_names) if type_names else None

    # The same path as the server's sync: the account's stored (encrypted)
    # Garmin login, start date and excluded types, its backoff and status.
    from .server.sync_worker import SyncManager

    cfg = load_config()
    manager = SyncManager(cfg)
    try:
        counts = manager.sync_user(
            cfg["local_user_id"],
            types=types,
            start=args.range[0] if args.range else None,
            end=args.range[1] if args.range else None,
            include_activities=want_activities or not type_names or want_profile,
            include_profile=want_profile or not type_names,
            refresh_profile=want_profile,
        )
    finally:
        manager.shutdown()
    if counts is None:
        raise SystemExit(
            "sync skipped or failed for this account (inactive, rate-limited, "
            "or Garmin refused the login); see the log above and the account's "
            "sync status in Settings"
        )

    total = sum(counts.values())
    logger.info(
        "Done. Fetched %d new rows across %s.",
        total, ", ".join(counts) or "none",
    )


if __name__ == "__main__":
    main()