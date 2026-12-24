"""User identity + Garmin-account binding for the multi-user server.

Holds the ``users`` table (identity, separate from Garmin data), password
hashing (bcrypt), JWT issue/verify, and the signup flow that binds a Garmin
account by logging in once and encrypting the resulting OAuth tokens (AES-GCM
via :mod:`.crypto`).

Signup supports Garmin's two-step verification: when the Garmin login requires
a verification code, ``register`` keeps the (unconfirmed) account and returns an
MFA challenge token; the browser asks the user for the code and submits it to
``confirm_mfa``, which resumes the login and finishes the bind. The in-flight
Garmin client is held in memory (single-process server, keyed by the challenge,
with a short TTL), so nothing MFA-related is persisted unencrypted.
"""

from __future__ import annotations

import logging
import re
import secrets
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any

import bcrypt
import jwt
from garminconnect import Garmin, GarminConnectAuthenticationError

from ..db import open_pg_pool
from ..fetcher import conn_utc_offset, user_today
from .crypto import Encryptor

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

#: How long a pending MFA challenge stays valid (seconds) before the user must
#: start registration again.
_MFA_TTL_S = 600

#: bcrypt only hashes the first 72 bytes and (since bcrypt 5) refuses anything
#: longer rather than truncating silently.
_MAX_PASSWORD_BYTES = 72

#: The earliest sync start date an account can set. A sync tries every day since
#: then, so a mistyped ancient year would never finish.
_MIN_SYNC_START = date(2000, 1, 1)

#: "Leave this column alone" marker for ``UserStore.set_sync_status`` fields
#: where None means "clear it".
_KEEP: Any = object()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode()


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("utf-8"))
    except ValueError:
        return False


def create_jwt(user_id: int, email: str, secret: str, ttl_hours: int) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "email": email,
        "iat": now,
        "exp": now + timedelta(hours=ttl_hours),
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def decode_jwt(token: str, secret: str) -> dict[str, Any]:
    return jwt.decode(token, secret, algorithms=["HS256"])


class UserStore:
    """Read/write access to the ``users`` identity table (no RLS on users)."""

    def __init__(self, url: str) -> None:
        self._pool = open_pg_pool(url, min_size=1, max_size=4)

    def _row(self, conn: Any, row: Any | None) -> dict[str, Any] | None:
        return dict(row) if row else None

    def create(
        self,
        *,
        email: str,
        password_hash: str,
        garmin_email: str,
        garmin_cred_enc: str,
    ) -> int:
        with self._pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO users (email, password_hash, garmin_email, "
                "garmin_cred_enc, created_at) VALUES (%s, %s, %s, %s, %s) "
                "RETURNING id",
                (email, password_hash, garmin_email, garmin_cred_enc, now_iso()),
            ).fetchone()
            return row["id"]

    def get_by_email(self, email: str) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = %s", (email,)
            ).fetchone()
            return self._row(conn, row)

    def get(self, user_id: int) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE id = %s", (user_id,)
            ).fetchone()
            return self._row(conn, row)

    def delete(self, user_id: int) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM users WHERE id = %s", (user_id,))

    def delete_unconfirmed(self, email: str) -> None:
        """Drop a signup that never finished binding Garmin, if there is one."""
        with self._pool.connection() as conn:
            conn.execute(
                "DELETE FROM users WHERE email = %s AND NOT confirmed", (email,)
            )

    def set_garmin_creds(
        self,
        user_id: int,
        garmin_cred_enc: str,
        tokens_enc: str,
        *,
        garmin_email: str | None = None,
    ) -> None:
        """Store the encrypted password + tokens (and the Garmin email, when
        the account is being re-linked to a different login)."""
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE users SET garmin_cred_enc = %s, tokens_enc = %s, "
                "garmin_email = COALESCE(%s, garmin_email) WHERE id = %s",
                (garmin_cred_enc, tokens_enc, garmin_email, user_id),
            )

    def confirm(self, user_id: int) -> bool:
        """Mark the Garmin bind known-good; False if the account is gone."""
        with self._pool.connection() as conn:
            return conn.execute(
                "UPDATE users SET confirmed = TRUE WHERE id = %s",
                (user_id,),
            ).rowcount > 0

    def set_sync_status(
        self,
        user_id: int,
        *,
        last_sync_at: str | None = None,
        error: str | None | object = _KEEP,
        fail_count: int | None = None,
        rate_limit_until: str | None | object = _KEEP,
    ) -> None:
        """Update the account's sync bookkeeping.

        ``last_sync_at`` / ``fail_count`` are left alone when None. ``error``
        and ``rate_limit_until`` are left alone only when omitted: passing
        None clears them, which is how a successful sync wipes the previous
        failure's message and backoff.
        """
        with self._pool.connection() as conn:
            sets = []
            params: list[Any] = []
            for col, val, skip in (
                ("last_sync_at", last_sync_at, None),
                ("sync_error", error, _KEEP),
                ("sync_fail_count", fail_count, None),
                ("rate_limit_until", rate_limit_until, _KEEP),
            ):
                if val is not skip:
                    sets.append(f"{col} = %s")
                    params.append(val)
            if not sets:
                return
            params.append(user_id)
            conn.execute(
                f"UPDATE users SET {', '.join(sets)} WHERE id = %s", params
            )

    def set_config(
        self,
        user_id: int,
        *,
        home_lat: str | None = None,
        home_lon: str | None = None,
        home_city: str | None = None,
        home_country: str | None = None,
        excluded_data_types: str | None = None,
        sync_start_date: str | None = None,
        reasoning_effort: str | None = None,
        auto_sync: bool | None = None,
    ) -> None:
        with self._pool.connection() as conn:
            sets = []
            params: list[Any] = []
            for col, val in (
                ("home_lat", home_lat),
                ("home_lon", home_lon),
                ("home_city", home_city),
                ("home_country", home_country),
                ("excluded_data_types", excluded_data_types),
                ("sync_start_date", sync_start_date),
                ("reasoning_effort", reasoning_effort),
                ("auto_sync", auto_sync),
            ):
                if val is not None:
                    sets.append(f"{col} = %s")
                    params.append(val)
            if not sets:
                return
            params.append(user_id)
            conn.execute(
                f"UPDATE users SET {', '.join(sets)} WHERE id = %s", params
            )

    def user_today(self, user_id: int) -> date:
        """The user's calendar date. While no synced data shows their UTC
        offset, the furthest-ahead date on Earth (UTC+14), so nobody's own
        "today" is taken for the future."""
        with self._pool.connection() as conn:
            conn.execute(
                "SELECT set_config('app.user_id', %s, true)", (str(user_id),)
            )
            offset = conn_utc_offset(conn)
        return user_today(timedelta(hours=14) if offset is None else offset)

    def clear_home(self, user_id: int) -> None:
        """Remove the home location and the forecast stored for it (syncs only
        refresh a forecast while there is a home, so it would linger)."""
        with self._pool.connection() as conn:
            conn.execute(
                "SELECT set_config('app.user_id', %s, true)", (str(user_id),)
            )
            conn.execute(
                "UPDATE users SET home_lat = NULL, home_lon = NULL, "
                "home_city = NULL, home_country = NULL WHERE id = %s",
                (user_id,),
            )
            for table in ("weather_forecast", "weather_hourly"):
                conn.execute(f"DELETE FROM {table} WHERE user_id = %s", (user_id,))

    def list_auto_sync(self) -> list[dict[str, Any]]:
        """Users who opted into scheduled auto-sync (per-account setting)."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM users WHERE active = TRUE AND auto_sync = TRUE "
                "ORDER BY id"
            ).fetchall()
            return [dict(r) for r in rows]

    def close(self) -> None:
        self._pool.close()


class AuthError(Exception):
    """A user-facing auth/signup error with an HTTP status."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class AuthService:
    """Register / login / token-verify for one server config."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.store = UserStore(cfg["db_url"])
        self.encryptor = Encryptor(cfg["enc_key"])
        self._secret = cfg["jwt_secret"]
        if not self._secret:
            raise RuntimeError("GARMIN_JWT_SECRET must be set in .env")
        self._ttl = cfg["jwt_ttl_hours"]
        # In-flight Garmin logins awaiting a verification code. Keyed by a
        # random challenge token; values hold the live Garmin client (whose MFA
        # session lives on the reusable requests.Session), the user/email to
        # finish binding, and a creation timestamp for the TTL.
        self._pending_mfa: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        self.store.close()

    # -- MFA ------------------------------------------------------------------

    def _prune_pending_mfa(self) -> None:
        now = time.time()
        for key in [
            k for k, v in self._pending_mfa.items()
            if now - v["created_at"] > _MFA_TTL_S
        ]:
            self._pending_mfa.pop(key, None)

    # -- tokens ---------------------------------------------------------------

    def _token(self, user_id: int, email: str) -> str:
        return create_jwt(user_id, email, self._secret, self._ttl)

    def current_user(self, token: str) -> dict[str, Any]:
        try:
            payload = decode_jwt(token, self._secret)
        except jwt.InvalidTokenError as exc:
            raise AuthError(401, "invalid or expired token") from exc
        user = self.store.get(int(payload["sub"]))
        if not user or not user["active"]:
            raise AuthError(401, "account not found or disabled")
        return user

    # -- signup ---------------------------------------------------------------

    def register(
        self, *, email: str, password: str, garmin_email: str, garmin_password: str
    ) -> dict[str, Any]:
        """Create an account and bind a Garmin account.

        The account is created and the Garmin login is attempted immediately as
        part of signup. Invalid Garmin credentials
        (``GarminConnectAuthenticationError``) or a transient Garmin block
        (rate-limit/Cloudflare/429) both delete the account and fail signup
        with a clear message. If Garmin requires a verification code (two-step
        verification), the account is kept as unconfirmed and an ``mfa_required``
        response with a one-time ``challenge`` token is returned — the caller
        must then submit the code to :meth:`confirm_mfa` to finish the bind.
        """
        email = (email or "").strip().lower()
        if not _EMAIL_RE.match(email):
            raise AuthError(400, "a valid email address is required")
        if not password or len(password) < 8:
            raise AuthError(400, "password must be at least 8 characters")
        if len(password.encode("utf-8")) > _MAX_PASSWORD_BYTES:
            raise AuthError(
                400, f"password must be at most {_MAX_PASSWORD_BYTES} bytes long"
            )
        if not garmin_email or not garmin_password:
            raise AuthError(400, "Garmin credentials are required to bind an account")

        existing = self.store.get_by_email(email)
        if existing and existing["confirmed"]:
            raise AuthError(409, "an account with this email already exists")

        cred_enc = self.encryptor.encrypt(garmin_password)
        # A signup abandoned at the MFA step may have been someone else's, so it
        # is replaced by a new account rather than reused: the new id leaves its
        # JWTs and pending MFA challenge pointing at nothing.
        self.store.delete_unconfirmed(email)
        user_id = self.store.create(
            email=email,
            password_hash=hash_password(password),
            garmin_email=garmin_email.strip(),
            garmin_cred_enc=cred_enc,
        )

        try:
            client, needs_mfa = self._garmin_login(garmin_email, garmin_password)
        except AuthError as exc:
            # Wrong credentials or a Garmin block: nothing is kept.
            logger.warning("Garmin login failed at signup for %s: %s", email, exc)
            self.store.delete(user_id)
            if exc.status_code == 502:
                exc.detail += " Nothing was created."
            raise

        if needs_mfa:
            # The account stays unconfirmed until the code is submitted.
            return self._mfa_challenge(client, user_id, email, cred_enc)

        self._finish_login(user_id, email, client, cred_enc)
        return {"status": "ok", "token": self._token(user_id, email)}

    def relink_garmin(
        self, user: dict[str, Any], *, garmin_email: str, garmin_password: str
    ) -> dict[str, Any]:
        """Replace an existing account's Garmin login (e.g. a changed password).

        Logs in to Garmin with the new credentials first; nothing stored
        changes unless that succeeds. Two-step verification works as at signup:
        an ``mfa_required`` response carries a ``challenge`` for
        :meth:`confirm_mfa`. A successful re-link also clears the sync error
        and backoff left by the old credentials.
        """
        garmin_email = (garmin_email or "").strip() or user["garmin_email"]
        if not garmin_password:
            raise AuthError(400, "the Garmin password is required")
        client, needs_mfa = self._garmin_login(garmin_email, garmin_password)
        cred_enc = self.encryptor.encrypt(garmin_password)
        if needs_mfa:
            return self._mfa_challenge(
                client, user["id"], user["email"], cred_enc, garmin_email=garmin_email
            )
        self._finish_login(
            user["id"], user["email"], client, cred_enc, garmin_email=garmin_email
        )
        return {"status": "ok"}

    def _garmin_login(self, garmin_email: str, garmin_password: str) -> tuple[Any, bool]:
        """Log in to Garmin once; returns (client, needs_mfa).

        Raises ``AuthError`` 400 for rejected credentials and 502 when Garmin
        can't be reached (rate limit / Cloudflare).
        """
        client = Garmin(
            email=garmin_email,
            password=garmin_password,
            is_cn=False,
            return_on_mfa=True,
        )
        # Skip the widget+cffi strategy: it scrapes an HTML widget and can
        # falsely report "MFA required" for accounts without two-step
        # verification (see fetcher._SKIP_GARMIN_STRATEGIES).
        client.client.skip_strategies = ["widget+cffi"]
        try:
            mfa_status, _ = client.login()
        except GarminConnectAuthenticationError as exc:
            # Wrong Garmin credentials (or a locked account).
            raise AuthError(400, f"invalid Garmin credentials: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - transient Garmin rate-limit / Cloudflare
            raise AuthError(
                502,
                "Couldn't log in to Garmin right now — Garmin is likely "
                "rate-limiting or Cloudflare-blocking this server (common from "
                f"a server IP): {type(exc).__name__}. Please try again in a "
                "few minutes.",
            ) from exc
        return client, mfa_status == "needs_mfa"

    def _mfa_challenge(
        self,
        client: Any,
        user_id: int,
        email: str,
        cred_enc: str,
        *,
        garmin_email: str | None = None,
    ) -> dict[str, Any]:
        """Park the in-flight Garmin client until its verification code arrives."""
        self._prune_pending_mfa()
        challenge = secrets.token_urlsafe(24)
        self._pending_mfa[challenge] = {
            "client": client,
            "user_id": user_id,
            "email": email,
            "cred_enc": cred_enc,
            "garmin_email": garmin_email,
            "created_at": time.time(),
        }
        return {"status": "mfa_required", "challenge": challenge}

    def confirm_mfa(self, *, challenge: str, code: str) -> dict[str, Any]:
        """Complete a Garmin two-step login started by :meth:`register`.

        Looks up the in-flight client by the challenge token, submits the
        user's verification code, then finishes binding the account (encrypts
        and stores the resulting tokens, marks it confirmed) and returns a JWT.
        """
        code = (code or "").strip()
        if not challenge or not code:
            raise AuthError(400, "an MFA challenge and verification code are required")
        self._prune_pending_mfa()
        entry = self._pending_mfa.get(challenge)
        if not entry:
            raise AuthError(410, "the MFA session expired or is invalid — please register again")
        client = entry["client"]
        try:
            # The client that started the login keeps its own pending session, so
            # resume_login needs no client_state here.
            client.resume_login(None, code)
        except GarminConnectAuthenticationError as exc:
            # Wrong/expired code: keep the session so the user can retry.
            raise AuthError(400, f"verification code rejected by Garmin: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - transient Garmin rate-limit / Cloudflare
            raise AuthError(
                502,
                "couldn't verify the code right now — Garmin is likely "
                f"rate-limiting this server: {type(exc).__name__}. Please try again.",
            ) from exc
        self._pending_mfa.pop(challenge, None)
        self._finish_login(
            entry["user_id"], entry["email"], client, entry["cred_enc"],
            garmin_email=entry.get("garmin_email"),
        )
        return {"status": "ok", "token": self._token(entry["user_id"], entry["email"])}

    def _finish_login(
        self,
        user_id: int,
        email: str,
        client: Any,
        cred_enc: str,
        *,
        garmin_email: str | None = None,
    ) -> None:
        """Store the verified credentials + fresh tokens and mark the bind good.

        Any sync error/backoff on the account belonged to the previous
        credentials, so it is cleared. A signup (no ``garmin_email``, which only
        a re-link passes) also turns on scheduled syncs. Fails if a newer signup for the same
        email replaced the account while this login was in flight.
        """
        if not self.store.confirm(user_id):
            raise AuthError(
                409, "this sign-up was replaced by a newer one — please sign in or register again"
            )
        tokens = client.client.dumps()
        self.store.set_garmin_creds(
            user_id, cred_enc, self.encryptor.encrypt(tokens),
            garmin_email=garmin_email,
        )
        self.store.set_sync_status(
            user_id, error=None, fail_count=0, rate_limit_until=None
        )
        if garmin_email is None:   # a signup, not a re-link
            self.store.set_config(user_id, auto_sync=True)

    # -- login ----------------------------------------------------------------

    def login(self, *, email: str, password: str) -> dict[str, Any]:
        user = self.store.get_by_email((email or "").strip().lower())
        if not user or not verify_password(password or "", user["password_hash"]):
            raise AuthError(401, "invalid email or password")
        if not user["active"]:
            raise AuthError(403, "account disabled")
        return {"status": "ok", "token": self._token(user["id"], user["email"])}

    # -- per-user config ------------------------------------------------------

    def get_user_config(self, user_id: int) -> dict[str, Any]:
        from ..datatypes import CONFIG_VISIBLE_TYPES, DATA_TYPES

        user = self.store.get(user_id) or {}
        return {
            "llm_configured": self.user_llm_configured(user),
            "home_city": user.get("home_city") or "",
            "home_country": user.get("home_country") or "",
            "excluded_data_types": [
                n.strip()
                for n in (user.get("excluded_data_types") or "").split(",")
                if n.strip()
            ],
            "auto_sync": bool(user.get("auto_sync")),
            "sync_start_date": user.get("sync_start_date") or "",
            "reasoning_effort": user.get("reasoning_effort") or "",
            "available_data_types": [
                t.as_dict() for t in DATA_TYPES.values() if t.name in CONFIG_VISIBLE_TYPES
            ],
        }

    def save_user_config(
        self,
        user_id: int,
        *,
        home_city: str | None = None,
        home_country: str | None = None,
        excluded_data_types: list[str] | None = None,
        auto_sync: bool | None = None,
        sync_start_date: str | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        from ..datatypes import CONFIG_VISIBLE_TYPES

        valid_types = set(CONFIG_VISIBLE_TYPES)
        if excluded_data_types is not None:
            unknown = sorted(t for t in excluded_data_types if t not in valid_types)
            if unknown:
                raise AuthError(
                    400,
                    f"unknown data type(s) to exclude: {', '.join(unknown)}. "
                    f"Valid configurable types: {', '.join(sorted(CONFIG_VISIBLE_TYPES))}",
                )
        # A reasoning effort must be a known level (or blank = fall back to the
        # server default from .env).
        effective_effort: str | None = None
        if reasoning_effort is not None:
            cleaned = (reasoning_effort or "").strip().lower()
            if cleaned and cleaned not in {"minimal", "low", "medium", "high"}:
                raise AuthError(
                    400, "reasoning effort must be minimal, low, medium, high (or blank)"
                )
            effective_effort = cleaned

        # An absent start date leaves the stored one untouched; a blank value
        # clears it; a non-empty value must be a real YYYY-MM-DD date that is not
        # in the future (the sync deletes the data from before it).
        effective_start: str | None = None
        if sync_start_date is not None:
            cleaned = sync_start_date.strip()
            if cleaned:
                try:
                    start = date.fromisoformat(cleaned)
                except ValueError as exc:
                    raise AuthError(
                        400, "sync start date must be YYYY-MM-DD (or blank)"
                    ) from exc
                if not _MIN_SYNC_START <= start <= self.store.user_today(user_id):
                    raise AuthError(
                        400,
                        "the sync start date must be between "
                        f"{_MIN_SYNC_START.isoformat()} and today",
                    )
                effective_start = start.isoformat()
            else:
                effective_start = ""
        # A home location is a city + country, geocoded to coordinates; a blank
        # city clears all of it.
        resolved_lat = resolved_lon = resolved_city = resolved_country = None
        if home_city:
            from .geocode import GeocodeError, geocode

            try:
                found = geocode(home_city, home_country or "")
            except GeocodeError as exc:
                raise AuthError(400, str(exc)) from exc
            resolved_lat = str(found["lat"])
            resolved_lon = str(found["lon"])
            resolved_city = found["city"]
            resolved_country = found["country"]
        elif home_city is None and home_country is not None:
            raise AuthError(400, "city is required to set a home location")
        if home_city == "":
            self.store.clear_home(user_id)
        self.store.set_config(
            user_id,
            home_lat=resolved_lat,
            home_lon=resolved_lon,
            home_city=resolved_city,
            home_country=resolved_country,
            excluded_data_types=(
                ",".join(excluded_data_types) if excluded_data_types is not None else None
            ),
            auto_sync=auto_sync,
            sync_start_date=effective_start,
            reasoning_effort=effective_effort,
        )

    def user_llm_configured(self, user: dict[str, Any]) -> bool:
        # The LLM provider is server-wide (see .env); a user is ready to chat
        # whenever the server has any API key or a local base URL configured.
        cfg = self.cfg
        if cfg.get("llm_api_key"):
            return True
        base = cfg.get("llm_base_url") or ""
        return bool(base) and (
            "localhost" in base or "127.0.0.1" in base or "host.docker" in base
        )
