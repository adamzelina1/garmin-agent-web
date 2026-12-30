"""FastAPI server: auth (JWT), per-user sync triggers, the read-only ask agent.

Serves a small same-origin JS frontend (``/static/index.html``) and a JSON
API:

- ``POST /auth/register``   — create account + bind Garmin (single-step login)
- ``POST /auth/register/mfa`` — submit Garmin verification code, finish bound
- ``POST /auth/login``      — email+password -> JWT
- ``POST /auth/garmin``     — re-link the caller's Garmin login (JWT)
- ``GET  /auth/me``         — current user (JWT)
- ``GET|PUT /auth/config``  — the caller's per-account settings (JWT)
- ``POST /sync``            — enqueue the caller's own sync (JWT)
- ``POST /sync/full``       — sync + full re-parse of the stored raw data (JWT)
- ``GET  /sync/status``     — sync status for the caller (JWT)
- ``POST /sync/detect-start`` — probe Garmin for the caller's first day of history (JWT)
- ``POST /cron/sync``       — daemon-only: enqueue every active user
- ``GET  /acwr``, ``GET /run-acwr`` — overall and running-only workload ratio (JWT)
- ``GET  /zone-paces``      — the learned run pace per HR zone (JWT)
- ``GET  /activities``      — synced activities in a date range (JWT)
- ``GET  /weather``         — the stored weather forecast (JWT)
- ``GET  /training/workouts``   — the caller's planned workouts (JWT, optional range)
- ``POST /training/workouts``   — add a workout (JWT)
- ``PATCH /training/workouts/{id}`` — partial update of a workout (JWT)
- ``DELETE /training/workouts/{id}`` — delete a workout (JWT, undoable)
- ``POST /training/undo``    — restore the whole season pre-destructive-edit (JWT)
- ``GET  /training/anchor``    — goal + week targets + resolved week (JWT)
- ``PATCH|DELETE /training/anchor`` — patch (or create) / delete the goal and week targets (JWT)
- ``POST /ask``             — run the read-only agent over SSE (JWT, per-user rows)
- ``GET  /ask/history``     — the stored conversation for the caller (JWT)
- ``POST /ask/stop``        — stop the question being answered (JWT)
- ``POST /ask/clear``       — drop the stored conversation, fresh session (JWT)
- ``POST /ask/compact``     — fold the stored conversation into a summary (JWT)
- ``POST /ask/chart``       — render a chart spec to Plotly JSON (JWT)

Every data-touching request runs as the read-only PG role with
``app.user_id`` set to the authenticated account; Row-Level Security scopes
all rows even if a future code path drops the agent's statement gate. Agent
state (conversation history, tool-call trace) is persisted per user
in the ``user_state`` table, so nothing user-facing lives on disk.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pydantic_ai.messages import (
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
)

from ..ask import (
    _SUMMARY_LABEL,
    ReadOnlyDB,
    _build_agent,
    _build_chart_figure,
    _error_text,
    _final_answer,
    _messages_token_estimate,
    _prune_session_messages,
    _record_turn,
    _stamp_history,
    _stamp_now,
    account_agent_cfg,
    compact,
)
from ..chat_format import (
    AnswerStream,
    extract_charts,
    messages_to_history,
    replace_workout_dumps,
)
from ..config import load_config
from ..db import ensure_schema, open_pg_pool
from ..fetcher import conn_utc_offset
from .auth import AuthError, AuthService, UserStore
from .ratelimit import RateLimiter
from .setup_db import agent_role_can_switch_user, ensure_roles
from .state import (
    PgPrinciples, PgProfile, TrainingAnchorStore, TrainingWorkoutStore,
    TrainingSeason, TrainingStore, UserState,
)
from .sync_worker import SyncManager

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"

#: A turn still running after this long is given up on: with nobody connected
#: there is nobody to press Stop.
_TURN_TIMEOUT_S = 600


@dataclass
class _Turn:
    """A question being answered right now."""

    question: str
    task: asyncio.Task[None]


# -- Request bodies ----------------------------------------------------------

class RegisterRequest(BaseModel):
    email: str
    password: str
    garmin_email: str
    garmin_password: str


class RegisterMFARequest(BaseModel):
    challenge: str
    code: str


class LoginRequest(BaseModel):
    email: str
    password: str


class GarminLinkRequest(BaseModel):
    garmin_password: str
    garmin_email: str | None = None


class AskRequest(BaseModel):
    question: str
    stream: bool = False


class ChartRequest(BaseModel):
    spec: dict[str, Any]


class ConfigRequest(BaseModel):
    home_city: str | None = None
    home_country: str | None = None
    excluded_data_types: list[str] | None = None
    auto_sync: bool | None = None
    sync_start_date: str | None = None
    reasoning_effort: str | None = None
    training_principles: str | None = None
    athlete_profile: str | None = None


class WorkoutStep(BaseModel):
    """One interval in a structured workout.

    ``kind`` is the step role (warmup/steady/work/recovery/strides/cooldown/rest) and a
    positive duration is required — use the friendly ``duration`` string
    (``"15m"``, ``"90s"``, ``"1:30"``) or a plain number of minutes, or
    ``duration_sec`` (whole seconds, the form steps are read back in).
    Intervals are written out step by step; the intensity target is an HR
    zone (required on every run step except strides and rest; strides take none).
    """

    kind: str = "steady"
    label: str | None = None
    duration: str | float | None = None
    duration_sec: float | None = None
    target_hr_zone: str | None = None


class TrainingWorkout(BaseModel):
    """A planned workout (full create body). Its minutes are its steps'
    total; ``distance_km`` is for non-run workouts only (a run's distance is
    estimated from its steps)."""

    planned_date: str
    activity_type: str
    title: str | None = None
    description: str | None = None
    distance_km: float | None = None
    target_hr_zone: str | None = None
    steps: list[WorkoutStep] | None = None
    status: str | None = None


class TrainingWorkoutPatch(BaseModel):
    """A partial workout edit — only the supplied fields change (PATCH)."""

    planned_date: str | None = None
    activity_type: str | None = None
    title: str | None = None
    description: str | None = None
    distance_km: float | None = None
    target_hr_zone: str | None = None
    steps: list[WorkoutStep] | None = None
    status: str | None = None


class TrainingWeek(BaseModel):
    """One calendar week's target, in minutes.

    Weeks are patched by ``week_start`` (any date; snapped to its Monday): only
    the weeks sent are written, a week sent with null minutes is cleared, and a
    new week needs its minutes.
    """

    week_start: str
    duration_min: int | None = None
    is_deload: bool | None = None


class TrainingAnchor(BaseModel):
    """The goal's fields plus week targets; only the fields sent change."""

    title: str | None = None
    sport: str | None = None
    start_date: str | None = None
    target_date: str | None = None
    target_distance_km: float | None = None
    target_time: str | None = None
    weeks: list[TrainingWeek] | None = None


# -- App state ---------------------------------------------------------------

def _readonly(
    request: Request,
    user_id: int,
    excluded_types: str = "",
    utc_offset: timedelta | None = None,
) -> ReadOnlyDB:
    """The agent's read-only handle for one user, on the shared agent pool.

    ``excluded_types`` hides columns the account can't have data for (disabled
    data types) so the agent's schema introspection stays lean and never costs
    tokens on metrics it will only ever see as NULL. ``utc_offset`` makes the
    handle's ``today()`` the user's date rather than the (UTC) server's.
    """
    cfg = request.app.state.cfg
    return ReadOnlyDB(
        cfg.get("readonly_db_url") or cfg["db_url"],
        user_id=user_id,
        excluded_types=excluded_types,
        pool=request.app.state.agent_pool,
        utc_offset=utc_offset,
    )


@contextmanager
def _user_conn(request: Request, user_id: int) -> Any:
    """A pooled app-role connection scoped to ``user_id`` for one transaction."""
    with request.app.state.pool.connection() as conn:
        conn.execute("SELECT set_config('app.user_id', %s, true)", (str(user_id),))
        yield conn


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _limit(limiter: RateLimiter, key: str, what: str) -> None:
    """429 when ``key`` has used up ``limiter``; otherwise count this attempt."""
    wait = limiter.retry_after(key)
    if wait:
        raise HTTPException(
            429,
            f"too many {what} — try again in about {max(1, round(wait / 60))} min",
            headers={"Retry-After": str(wait)},
        )
    limiter.record(key)


def create_app(cfg: dict[str, Any] | None = None) -> FastAPI:
    cfg = cfg or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ensure_roles(
            cfg.get("admin_db_url", ""), cfg["db_url"], cfg.get("readonly_db_url", "")
        )
        ensure_schema(cfg["db_url"])
        agent_url = cfg.get("readonly_db_url") or ""
        if not agent_url:
            logger.warning(
                "GARMIN_READONLY_DB_URL not set — agent connects as the writer role"
            )
        elif agent_role_can_switch_user(agent_url):
            raise RuntimeError(
                "the agent's database role can still call set_config(), so a "
                "query could switch app.user_id and read another account. Set "
                "GARMIN_ADMIN_DB_URL so the server can lock it down at startup, "
                "or run as a superuser: REVOKE EXECUTE ON FUNCTION "
                "pg_catalog.set_config(text, text, boolean) FROM PUBLIC; GRANT "
                "EXECUTE ON FUNCTION pg_catalog.set_config(text, text, boolean) "
                "TO garmin_app;"
            )
        auth = AuthService(cfg)
        sync = SyncManager(cfg)
        state = UserState(cfg["db_url"])
        training = TrainingStore(cfg["db_url"])
        app.state.auth = auth
        app.state.sync = sync
        app.state.state = state
        app.state.training = training
        app.state.workouts = training.workouts
        app.state.anchor = training.anchor
        app.state.cfg = cfg
        #: The running turn of each account that has one, by user id.
        app.state.turns = {}
        # Shared pools: one for the app role's per-user reads, one for the
        # agent role. Both scope every transaction to a user, so sharing a
        # connection across requests can't leak rows between accounts.
        app.state.pool = open_pg_pool(cfg["db_url"], min_size=1, max_size=8)
        app.state.agent_pool = open_pg_pool(
            agent_url or cfg["db_url"], min_size=1, max_size=8
        )
        sync.start()
        logger.info("garmin server started")
        try:
            yield
        finally:
            running = [turn.task for turn in app.state.turns.values()]
            for task in running:
                task.cancel()
            if running:
                await asyncio.wait(running)
            sync.shutdown()
            app.state.agent_pool.close()
            app.state.pool.close()
            state.close()
            training.close()
            auth.close()

    app = FastAPI(title="Garmin Agent", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    # Attempt limits (see ``ratelimit``). Signup and re-link each cost a Garmin
    # login from this server's IP, so they are capped per caller and overall.
    login_limit = RateLimiter(10, 5 * 60)
    signup_limit = RateLimiter(5, 60 * 60)
    signup_total = RateLimiter(20, 60 * 60)
    mfa_limit = RateLimiter(10, 10 * 60)
    relink_limit = RateLimiter(5, 60 * 60)

    @app.exception_handler(AuthError)
    def auth_error(_request: Request, exc: AuthError) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    # -- dependencies ---------------------------------------------------------

    def get_user(request: Request, authorization: str | None = Header(None)) -> dict:
        auth: AuthService = request.app.state.auth
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(401, "missing bearer token")
        token = authorization.split(" ", 1)[1].strip()
        return auth.current_user(token)

    # -- frontend -------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index() -> FileResponse:
        return FileResponse(str(_STATIC_DIR / "index.html"))

    # -- auth -----------------------------------------------------------------

    def start_first_sync(request: Request, result: dict[str, Any]) -> dict[str, Any]:
        """Begin downloading the history of an account that just got linked."""
        if "token" in result:
            user = request.app.state.auth.current_user(result["token"])
            if user["last_sync_at"] is None:
                request.app.state.sync.enqueue(user["id"])
        return result

    @app.post("/auth/register")
    def register(body: RegisterRequest, request: Request) -> dict[str, Any]:
        auth: AuthService = request.app.state.auth
        if not request.app.state.cfg.get("allow_signup", True):
            raise HTTPException(403, "sign-ups are disabled on this server")
        _limit(signup_limit, _client_ip(request), "sign-up attempts")
        _limit(signup_total, "all", "sign-ups on this server right now")
        return start_first_sync(request, auth.register(
            email=body.email,
            password=body.password,
            garmin_email=body.garmin_email,
            garmin_password=body.garmin_password,
        ))

    @app.post("/auth/register/mfa")
    def register_mfa(body: RegisterMFARequest, request: Request) -> dict[str, Any]:
        """Finish a signup that hit Garmin two-step verification by submitting
        the code the user was sent. ``challenge`` is from the ``mfa_required``
        response of ``POST /auth/register``."""
        auth: AuthService = request.app.state.auth
        _limit(mfa_limit, _client_ip(request), "verification attempts")
        return start_first_sync(
            request, auth.confirm_mfa(challenge=body.challenge, code=body.code)
        )

    @app.post("/auth/login")
    def login(body: LoginRequest, request: Request) -> dict[str, Any]:
        auth: AuthService = request.app.state.auth
        # Only failed attempts count, per caller + account, so a correct
        # password is never locked out by its own successful logins.
        key = f"{_client_ip(request)}|{body.email.strip().lower()}"
        wait = login_limit.retry_after(key)
        if wait:
            raise HTTPException(
                429,
                "too many failed sign-in attempts — try again in about "
                f"{max(1, round(wait / 60))} min",
                headers={"Retry-After": str(wait)},
            )
        try:
            return auth.login(email=body.email, password=body.password)
        except AuthError as exc:
            if exc.status_code == 401:
                login_limit.record(key)
            raise

    @app.post("/auth/garmin")
    def relink_garmin(
        body: GarminLinkRequest, request: Request, user: dict = Depends(get_user)
    ) -> dict[str, Any]:
        """Replace the caller's stored Garmin login (e.g. after a password
        change). Verified by logging in to Garmin; ``mfa_required`` responses
        are finished through ``POST /auth/register/mfa`` like a signup."""
        auth: AuthService = request.app.state.auth
        _limit(relink_limit, str(user["id"]), "Garmin re-link attempts")
        return auth.relink_garmin(
            user,
            garmin_email=body.garmin_email or "",
            garmin_password=body.garmin_password,
        )

    @app.get("/auth/me")
    def me(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        auth: AuthService = request.app.state.auth
        return {
            "id": user["id"],
            "email": user["email"],
            "garmin_email": user["garmin_email"],
            "confirmed": user["confirmed"],
            "active": user["active"],
            "last_sync_at": user["last_sync_at"],
            "sync_error": user["sync_error"],
            "auto_sync": bool(user.get("auto_sync")),
            "llm_configured": auth.user_llm_configured(user),
        }

    @app.get("/auth/config")
    def get_config(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        auth: AuthService = request.app.state.auth
        data = auth.get_user_config(user["id"])
        state: UserState = request.app.state.state
        data["training_principles"] = PgPrinciples(state, user["id"]).get()
        data["athlete_profile"] = PgProfile(state, user["id"]).get()
        return data

    @app.put("/auth/config")
    def put_config(
        body: ConfigRequest, request: Request, user: dict = Depends(get_user)
    ) -> dict[str, Any]:
        auth: AuthService = request.app.state.auth
        # Only write fields the client actually sent. Partial updates (e.g. the
        # auto-sync toggle, the sync start date) must never reset unrelated
        # settings to empty via Pydantic defaults.
        kwargs: dict[str, Any] = {}
        if body.home_city is not None:
            kwargs["home_city"] = body.home_city.strip()
        if body.home_country is not None:
            kwargs["home_country"] = body.home_country.strip()
        if body.excluded_data_types is not None:
            kwargs["excluded_data_types"] = [
                t.strip().lower() for t in body.excluded_data_types if t.strip()
            ]
        if body.auto_sync is not None:
            kwargs["auto_sync"] = body.auto_sync
        if body.sync_start_date is not None:
            kwargs["sync_start_date"] = body.sync_start_date
        if body.reasoning_effort is not None:
            kwargs["reasoning_effort"] = body.reasoning_effort
        # Principles and profile live in ``user_state`` (not the users table), so
        # they are written separately. They are checked first, and the config save
        # checks its own fields before writing, so a rejected value never leaves
        # the request half-applied.
        try:
            if body.training_principles is not None:
                PgPrinciples.clean(body.training_principles)
            if body.athlete_profile is not None:
                PgProfile.clean(body.athlete_profile)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        auth.save_user_config(user["id"], **kwargs)
        state: UserState = request.app.state.state
        if body.training_principles is not None:
            PgPrinciples(state, user["id"]).set(body.training_principles)
        if body.athlete_profile is not None:
            PgProfile(state, user["id"]).set(body.athlete_profile)
        return {"status": "ok"}

    # -- sync -----------------------------------------------------------------

    @app.post("/sync")
    def trigger_sync(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        sync: SyncManager = request.app.state.sync
        return {
            "queued": sync.enqueue(user["id"]),
            "running": sync.is_running(user["id"]),
        }

    @app.post("/sync/full")
    def trigger_sync_full(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        """Sync + full re-parse: fetch new data, then rebuild the typed tables
        (daily_metrics, activity summaries, detail series) from raw, ignoring
        the incremental parse markers — for recovering bugged rows.
        """
        sync: SyncManager = request.app.state.sync
        return {
            "queued": sync.enqueue(user["id"], force_reparse=True),
            "running": sync.is_running(user["id"]),
        }

    @app.post("/sync/detect-start")
    def detect_sync_start(
        request: Request, user: dict = Depends(get_user)
    ) -> dict[str, Any]:
        """Probe Garmin for the first day of the caller's history.

        Only reports the date; the client saves it as ``sync_start_date``.
        Blocks for the probe (tens of paced Garmin calls).
        """
        sync: SyncManager = request.app.state.sync
        try:
            found = sync.detect_start(user["id"])
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - surface Garmin failures
            raise HTTPException(
                502, f"couldn't reach Garmin: {type(exc).__name__}: {exc}"[:300]
            ) from exc
        return {"start_date": found}

    @app.get("/sync/status")
    def sync_status(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        store: UserStore = request.app.state.auth.store
        row = store.get(user["id"]) or {}
        return {
            "running": request.app.state.sync.is_running(user["id"]),
            "progress": request.app.state.sync.progress(user["id"]),
            "last_sync_at": row.get("last_sync_at"),
            "sync_error": row.get("sync_error"),
            "rate_limit_until": row.get("rate_limit_until"),
        }

    @app.post("/cron/sync")
    def cron_sync(
        request: Request, authorization: str | None = Header(None)
    ) -> dict[str, Any]:
        cfg = request.app.state.cfg
        expected = cfg.get("cron_token", "")
        if not expected or authorization != f"Bearer {expected}":
            raise HTTPException(403, "invalid cron token")
        enqueued = request.app.state.sync.cron_sync()
        return {"enqueued": enqueued}

    @app.get("/acwr")
    def acwr(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        """The user's Acute-to-Chronic Workload Ratio.

        Read from the stored ``derived_metrics`` table (metric 'acwr'),
        recomputed once per sync from the daily training load in
        ``activity_summaries``. Returns the per-day series plus the most
        recent day with a ratio.
        """
        from ..workload import read_series

        with _user_conn(request, user["id"]) as conn:
            days = read_series(conn)
        scored = [d for d in days if d.get("acwr") is not None]
        return {"today": scored[-1] if scored else None, "days": days}

    @app.get("/run-acwr")
    def run_acwr(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        """The user's running-isolated Acute-to-Chronic Workload Ratio.

        Read from the stored ``derived_metrics`` table (metric 'run_acwr'),
        recomputed once per sync from the daily running distance in
        ``activity_summaries`` — foot-strike volume only, so cycling/swimming
        cannot mask low running volume. Returns the per-day series plus the most
        recent day with a ratio.
        """
        from ..run_workload import read_series

        with _user_conn(request, user["id"]) as conn:
            days = read_series(conn)
        scored = [d for d in days if d.get("run_acwr") is not None]
        return {"today": scored[-1] if scored else None, "days": days}

    @app.get("/zone-paces")
    def zone_paces(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        """The learned running pace per HR zone (stored in ``derived_metrics``,
        recomputed each sync). ``paces`` is None until a sync has a lactate
        threshold and HR zones to work from."""
        from ..zone_pace import HALF_LIFE_DAYS, read_zone_paces

        with _user_conn(request, user["id"]) as conn:
            paces = read_zone_paces(conn)
        return {
            "paces": paces,
            "half_life_days": HALF_LIFE_DAYS,
        }

    # -- training workouts ----------------------------------------------------

    @app.get("/training/workouts")
    def training_workout_list(
        request: Request,
        user: dict = Depends(get_user),
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> dict[str, Any]:
        """The user's planned workouts, optionally in an inclusive date range."""
        from datetime import date as _date

        for label, value in (("from_date", from_date), ("to_date", to_date)):
            if value:
                try:
                    _date.fromisoformat(value)
                except ValueError as exc:
                    raise HTTPException(
                        400, f"{label} must be a YYYY-MM-DD date (or blank)"
                    ) from exc
        workouts: TrainingWorkoutStore = request.app.state.workouts
        return {"workouts": workouts.list(user["id"], from_date, to_date)}

    def _apply(request: Request, user_id: int, spec: dict[str, Any]) -> dict[str, Any]:
        """Every plan write goes through the one transactional writer (the
        same path as the agent); a bad edit is a 400."""
        training: TrainingStore = request.app.state.training
        try:
            return training.apply(user_id, spec)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/training/workouts")
    def training_workout_create(
        body: TrainingWorkout, request: Request, user: dict = Depends(get_user)
    ) -> dict[str, Any]:
        result = _apply(request, user["id"], {"workouts": [body.model_dump()]})
        workouts: TrainingWorkoutStore = request.app.state.workouts
        return workouts.get(user["id"], result["workouts"]["added_ids"][0])

    @app.post("/training/undo")
    def training_undo(
        request: Request, user: dict = Depends(get_user)
    ) -> dict[str, Any]:
        """Restore the whole season from the last destructive-edit snapshot; a
        400 once the plan has changed since that edit."""
        training: TrainingStore = request.app.state.training
        try:
            restored = training.undo(user["id"])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"restored": restored}

    @app.patch("/training/workouts/{workout_id}")
    def training_workout_patch(
        workout_id: int,
        body: TrainingWorkoutPatch,
        request: Request,
        user: dict = Depends(get_user),
    ) -> dict[str, Any]:
        """Partial workout update — only the fields sent change.

        This is the edit path the plan tab uses (including drag-and-drop), so
        moving a workout never clears its title, steps or status.
        """
        workouts: TrainingWorkoutStore = request.app.state.workouts
        if workouts.get(user["id"], workout_id) is None:
            raise HTTPException(404, "workout not found")
        data = body.model_dump(exclude_unset=True)
        _apply(request, user["id"], {"workouts": [{**data, "id": workout_id}]})
        return workouts.get(user["id"], workout_id)

    @app.delete("/training/workouts/{workout_id}")
    def training_workout_delete(
        workout_id: int, request: Request, user: dict = Depends(get_user)
    ) -> dict[str, Any]:
        result = _apply(request, user["id"], {"delete_ids": [workout_id]})
        if not result["workouts"]["deleted"]:
            raise HTTPException(404, "workout not found")
        return {"status": "ok"}

    @app.get("/activities")
    def activities_get(
        request: Request,
        user: dict = Depends(get_user),
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> dict[str, Any]:
        """The user's synced activities in an inclusive date range.

        Lightweight read for the Training Plan tab's weekly progress (actual
        minutes vs the week target). Returns activity_id, start_date,
        activity_type, distance_km and duration_hours.
        """
        from datetime import date as _date

        for label, value in (("from_date", from_date), ("to_date", to_date)):
            if value:
                try:
                    _date.fromisoformat(value)
                except ValueError as exc:
                    raise HTTPException(
                        400, f"{label} must be a YYYY-MM-DD date (or blank)"
                    ) from exc
        if not from_date or not to_date:
            raise HTTPException(400, "pass both from_date and to_date")

        with _user_conn(request, user["id"]) as conn:
            rows = conn.execute(
                "SELECT activity_id, start_date, activity_type, distance_km, "
                "duration_hours FROM activity_summaries "
                "WHERE user_id = %s AND start_date >= %s AND start_date <= %s "
                "ORDER BY start_date",
                (user["id"], from_date, to_date),
            ).fetchall()
        return {"activities": [dict(r) for r in rows]}

    # -- long-term anchor -----------------------------------------------------

    @app.get("/training/anchor")
    def training_anchor_get(
        request: Request, user: dict = Depends(get_user),
        week_start: str | None = None,
    ) -> dict[str, Any]:
        """The goal (or None), every week target and ``weekly_target``.

        ``week_start`` (YYYY-MM-DD, default today) selects the week reported as
        ``weekly_target`` (see ``TrainingAnchorStore.resolve``, the same
        resolution the agent's tools use).
        """
        if week_start:
            from datetime import date as _date

            try:
                _date.fromisoformat(week_start)
            except ValueError as exc:
                raise HTTPException(
                    400, "week_start must be a YYYY-MM-DD date"
                ) from exc
        anchor: TrainingAnchorStore = request.app.state.anchor
        return anchor.resolve(user["id"], week_start)

    @app.patch("/training/anchor")
    def training_anchor_update(
        body: TrainingAnchor, request: Request, user: dict = Depends(get_user),
    ) -> dict[str, Any]:
        """Patch the goal and/or week targets (only the fields sent change);
        goal fields create the goal when the account has none.

        Goes through the same transactional ``TrainingStore.apply`` as the
        agent, so rewritten weeks are snapshotted for undo in the same
        transaction.
        """
        _apply(request, user["id"], {"anchor": body.model_dump(exclude_unset=True)})
        anchor: TrainingAnchorStore = request.app.state.anchor
        return anchor.resolve(user["id"])

    @app.delete("/training/anchor")
    def training_anchor_delete(
        request: Request, user: dict = Depends(get_user)
    ) -> dict[str, Any]:
        """Delete the goal (undoable); week targets and workouts stay."""
        result = _apply(request, user["id"], {"anchor": {"delete_goal": True}})
        if not result["anchor"]["deleted_goal"]:
            raise HTTPException(404, "no goal to delete")
        return {"status": "ok"}

    # -- weather ---------------------------------------------------------------

    @app.get("/weather")
    def weather_get(
        request: Request,
        user: dict = Depends(get_user),
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> dict[str, Any]:
        """The user's stored daily weather forecast (min/max degC, precip, wind),
        with ``hours`` on today and tomorrow (empty on later days).

        Populated by the sync worker from Open-Meteo on each sync, so this is
        read-only and never hits an external API on a page view. With no dates
        the window today..(today+15) is returned (whatever has been synced).
        """
        from datetime import date as _date, timedelta as _timedelta

        for label, value in (("from_date", from_date), ("to_date", to_date)):
            if value:
                try:
                    _date.fromisoformat(value)
                except ValueError as exc:
                    raise HTTPException(
                        400, f"{label} must be a YYYY-MM-DD date (or blank)"
                    ) from exc

        today = _date.today()
        if from_date is None and to_date is None:
            start, end = today, today + _timedelta(days=15)
        elif from_date is None or to_date is None:
            raise HTTPException(400, "pass both from_date and to_date, or neither")
        else:
            start, end = _date.fromisoformat(from_date), _date.fromisoformat(to_date)
        if end < start:
            raise HTTPException(400, "to_date must not be before from_date")

        with _user_conn(request, user["id"]) as conn:
            rows = conn.execute(
                "SELECT calendar_date AS date, temp_max_c, temp_min_c, precip_mm, "
                "wind_max_kmh, condition_code, source, fetched_at "
                "FROM weather_forecast "
                "WHERE user_id = %s AND calendar_date >= %s AND calendar_date <= %s "
                "ORDER BY calendar_date",
                (user["id"], start.isoformat(), end.isoformat()),
            ).fetchall()
            hour_rows = conn.execute(
                "SELECT calendar_date, hour, temp_c, precip_chance_pct, wind_kmh, "
                "condition_code, is_day FROM weather_hourly "
                "WHERE user_id = %s AND calendar_date >= %s AND calendar_date <= %s "
                "ORDER BY calendar_date, hour",
                (user["id"], start.isoformat(), end.isoformat()),
            ).fetchall()
        hours: dict[str, list[dict[str, Any]]] = {}
        for r in hour_rows:
            hour = dict(r)
            hours.setdefault(hour.pop("calendar_date"), []).append(hour)
        return {"days": [{**r, "hours": hours.get(r["date"], [])} for r in rows]}

    # -- ask ------------------------------------------------------------------

    def _require_llm(request: Request, user: dict) -> dict[str, Any]:
        """The user's agent config, or 503 when no LLM is configured."""
        auth: AuthService = request.app.state.auth
        if not auth.user_llm_configured(user):
            raise HTTPException(
                503,
                "the LLM agent is not configured: set LLM_API_KEY (or a local "
                "LLM_BASE_URL with LLM_MODEL) in the server .env and restart",
            )
        return account_agent_cfg(request.app.state.cfg, user)

    def _user_readonly(request: Request, user: dict) -> ReadOnlyDB:
        """The agent's handle for one request, dated in the user's zone (the
        offset needs the raw payloads, which only the app role can read)."""
        with _user_conn(request, user["id"]) as conn:
            offset = conn_utc_offset(conn)
        return _readonly(
            request, user["id"],
            excluded_types=user.get("excluded_data_types") or "",
            utc_offset=offset,
        )

    def _user_agent(
        request: Request,
        user: dict,
        user_cfg: dict[str, Any],
        db: ReadOnlyDB,
        *,
        charts: dict[str, Any] | None = None,
        on_status: Any = None,
    ) -> Any:
        """The agent for one user's request, wired to their state stores."""
        state: UserState = request.app.state.state
        return _build_agent(
            user_cfg,
            db,
            principles=PgPrinciples(state, user["id"]),
            profile=PgProfile(state, user["id"]),
            training=TrainingSeason(
                request.app.state.training, user["id"], today=db.today
            ),
            charts=charts,
            on_status=on_status,
        )

    def _stored_history(request: Request, user: dict) -> list[Any]:
        """The stored session (empty for a fresh one).

        Re-cleaned on load so a session saved before leaked tool-call markup
        was stripped doesn't feed that markup back to the model.
        """
        messages = request.app.state.state.get_session_messages(user["id"])
        return _prune_session_messages(messages) if messages else []

    def _finish_turn(
        request: Request,
        user: dict,
        result: Any,
        answer: str,
        charts: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist and shape one completed turn for the client."""
        text, specs = extract_charts(answer, slots=True)
        messages = _prune_session_messages(result.all_messages())
        request.app.state.state.set_session_messages(user["id"], messages)
        return {
            "answer": replace_workout_dumps(text),
            "chart_specs": specs,
            "chart_figures": [charts.get(s.get("sql", "").strip()) for s in specs],
            "tokens": _messages_token_estimate(messages),
        }

    async def _run_turn(
        request: Request,
        user: dict,
        user_cfg: dict[str, Any],
        db: ReadOnlyDB,
        question: str,
        queue: asyncio.Queue[tuple[str, Any]],
    ) -> None:
        """Answer one question, saving and tracing the turn. What happens is
        put on ``queue`` as (event, payload): ``status`` / ``delta`` /
        ``narration`` while it works, then one of ``done`` / ``error`` /
        ``stopped``. It runs as its own task, so a client that disconnects
        doesn't cost the answer: it is in the history when they come back."""
        started = time.monotonic()
        loop = asyncio.get_running_loop()
        # Figures the chart tool validated during this turn, keyed by SQL.
        # Per turn, so a figure can never reach another user.
        charts: dict[str, Any] = {}
        agent_run: Any = None

        def record(run: Any, **outcome: Any) -> None:
            """Trace the turn. Losing the trace must not lose the answer."""
            try:
                _record_turn(
                    user_cfg, question, run, seconds=time.monotonic() - started,
                    trace_writer=lambda r: request.app.state.state.append_trace(user["id"], r),
                    **outcome,
                )
            except Exception:
                logger.exception("could not trace a turn of user %s", user["id"])

        def on_status(msg: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ("status", {"text": msg}))

        try:
            agent = _user_agent(
                request, user, user_cfg, db, charts=charts, on_status=on_status
            )
            history = _stamp_history(_stored_history(request, user), db.utc_offset)

            # ``agent.run_stream`` treats the *first* text part as the
            # final output and stops the graph there, so a model that
            # narrates before a tool call ("Let me check…") would have
            # that preamble returned as the whole answer. ``agent.iter``
            # streams the same text but always runs the graph to
            # completion, so the real final output is captured.
            #
            # Text is forwarded as it arrives. Text in a response that
            # *also* carries a tool call turns out to be pre-tool
            # narration, not the answer: the ``narration`` event takes
            # it back out of the bubble and shows it as the status line.
            leaked = False
            async with (
                asyncio.timeout(_TURN_TIMEOUT_S),
                agent.iter(
                    _stamp_now(question, db.utc_offset), message_history=history or None
                ) as agent_run,
            ):
                async for node in agent_run:
                    if not agent.is_model_request_node(node):
                        continue
                    answer = AnswerStream()
                    shown = narrating = False
                    async with node.stream(agent_run.ctx) as stream:
                        async for event in stream:
                            if isinstance(event, PartStartEvent) and isinstance(event.part, ToolCallPart):
                                if shown:
                                    queue.put_nowait(("narration", {"text": answer.text}))
                                shown, narrating = False, True
                                continue
                            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                                delta = event.part.content
                            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                                delta = event.delta.content_delta
                            else:
                                continue
                            if narrating or leaked:
                                continue
                            if text := answer.feed(delta):
                                shown = True
                                queue.put_nowait(("delta", {"text": text}))
                    if narrating or leaked:
                        continue
                    if text := answer.finish():
                        queue.put_nowait(("delta", {"text": text}))
                    # A tool call the model spelled out as text: the
                    # agent sends the model back to make it for real, and
                    # whatever it says after that arrives with ``done``.
                    leaked = answer.leaked

            result = agent_run.result
            if result is None:
                raise RuntimeError("agent run finished without a result")
            final = _final_answer(result)
            payload = _finish_turn(request, user, result, final, charts)
        except asyncio.CancelledError:
            record(agent_run, error="stopped")
            queue.put_nowait(("stopped", {}))
            raise
        except TimeoutError:
            logger.warning("ask timed out for user %s", user["id"])
            why = f"It took longer than {_TURN_TIMEOUT_S // 60} minutes."
            record(agent_run, error=why)
            queue.put_nowait(("error", {"error": why}))
        except Exception as exc:  # noqa: BLE001 - a bad question must not crash the server
            logger.exception("ask failed for user %s", user["id"])
            record(agent_run, error=_error_text(exc))
            queue.put_nowait(("error", {"error": _error_text(exc)}))
        else:
            record(result, answer=final)
            queue.put_nowait(("done", payload))
        finally:
            db.close()

    async def _stop_turn(request: Request, user: dict) -> bool:
        """Cancel the user's running turn, if any, and wait until it is gone."""
        turn = request.app.state.turns.get(user["id"])
        if turn is None:
            return False
        turn.task.cancel()
        await asyncio.wait([turn.task])
        return True

    @app.post("/ask")
    async def ask(
        body: AskRequest, request: Request, user: dict = Depends(get_user)
    ):
        """Answer a question, over SSE or as one JSON reply. One turn at a time
        per account: two would each save the conversation without the other."""
        turns: dict[int, _Turn] = request.app.state.turns
        user_cfg = _require_llm(request, user)
        if user["id"] in turns:
            raise HTTPException(
                409, "your previous question is still being answered: wait for it or stop it"
            )
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        task = asyncio.create_task(_run_turn(
            request, user, user_cfg, _user_readonly(request, user), body.question, queue
        ))
        turns[user["id"]] = _Turn(body.question, task)
        task.add_done_callback(lambda _: turns.pop(user["id"], None))

        async def events():
            while True:
                event, payload = await queue.get()
                yield event, payload
                if event in ("done", "error", "stopped"):
                    return

        if not (body.stream or request.headers.get("accept") == "text/event-stream"):
            async for event, payload in events():
                if event == "done":
                    return payload
                if event == "error":
                    raise HTTPException(500, f"ask failed: {payload['error']}")
            raise HTTPException(409, "the question was stopped")

        async def sse():
            async for event, payload in events():
                yield f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            sse(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/ask/stop")
    async def ask_stop(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        """Stop the running turn. Nothing of it is kept in the conversation;
        a change it already made to the training plan stays (and can be undone)."""
        return {"stopped": await _stop_turn(request, user)}

    @app.get("/ask/history")
    def ask_history(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        """The stored conversation in openai-style {role, content} pairs, for
        rendering the resumed session in the UI on login/reload. Stored
        assistant messages keep the raw markdown (including <chart> blocks), so
        the same post-processing as the live ask path is applied here: charts
        are extracted to chart_specs (the client draws each via /ask/chart) and
        plan dumps are replaced with the <plan_table /> marker. A compacted
        session opens with its summary as a user message; it comes back as a
        ``summary`` item so the client shows a note, not a message the user
        never wrote. ``tokens`` counts what the next turn will actually send
        (the slimmed session), like the live ask path. ``pending`` is the
        question still being answered, if any: it joins the history once done."""
        # Read before the history: a turn that ends in between is then in it.
        turn = request.app.state.turns.get(user["id"])
        messages = _stored_history(request, user)
        history = messages_to_history(messages)
        for item in history:
            if item.get("role") == "user" and item["content"].startswith(_SUMMARY_LABEL):
                item["role"] = "summary"
            elif item.get("role") in ("assistant", "bot"):
                text, specs = extract_charts(item["content"], slots=True)
                item["content"] = replace_workout_dumps(text)
                item["chart_specs"] = specs
        return {
            "history": history,
            "pending": turn.question if turn else None,
            "tokens": _messages_token_estimate(messages),
        }

    @app.post("/ask/clear")
    async def ask_clear(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        """Start a fresh session: drop the stored conversation so the next ask
        resumes with no prior context. A running turn is stopped first, or it
        would bring the old conversation back when it saves."""
        await _stop_turn(request, user)
        state: UserState = request.app.state.state
        state.clear_session(user["id"])
        return {"status": "ok"}

    @app.post("/ask/compact")
    def ask_compact(request: Request, user: dict = Depends(get_user)) -> dict[str, Any]:
        """Fold the stored conversation into a compact summary, so the next turn
        resumes from a small seed instead of the whole transcript. Called by the
        chat's Compact button — never automatically."""
        user_cfg = _require_llm(request, user)
        if user["id"] in request.app.state.turns:
            raise HTTPException(409, "a question is still being answered: wait for it or stop it")
        state: UserState = request.app.state.state
        # Slimmed first, as a turn would send it: the summary model has no use
        # for past reasoning or full tool dumps.
        messages = _stored_history(request, user)
        if not messages:
            return {"tokens": 0, "unchanged": True}
        db = _user_readonly(request, user)
        try:
            compacted = compact(
                _user_agent(request, user, user_cfg, db), messages, db.utc_offset
            )
        except Exception as exc:  # noqa: BLE001 - surface model failures
            logger.exception("compact failed for user %s", user["id"])
            raise HTTPException(
                502,
                "the AI model could not summarize the conversation. Nothing was "
                "changed; please try again in a few minutes.",
            ) from exc
        finally:
            db.close()
        state.set_session_messages(user["id"], compacted)
        return {
            "tokens": _messages_token_estimate(compacted),
            "unchanged": compacted is messages,
        }

    @app.post("/ask/chart")
    def ask_chart(
        body: ChartRequest, request: Request, user: dict = Depends(get_user)
    ) -> dict[str, Any]:
        """Draw a chart spec by running its SQL as the requesting user (RLS)."""
        sql = body.spec.get("sql")
        if not isinstance(sql, str):
            raise HTTPException(400, "chart spec needs a string 'sql' key")
        db = _readonly(request, user["id"])
        try:
            figure = _build_chart_figure(body.spec, db.run_sql(sql))
            return json.loads(figure.to_json())
        except Exception as exc:  # noqa: BLE001 - invalid spec -> client error
            raise HTTPException(400, f"invalid chart spec: {exc}") from exc
        finally:
            db.close()

    return app


app = create_app()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="garmin-server", description="Run the multi-user Garmin web server."
    )
    parser.add_argument(
        "--host", default="0.0.0.0", help="bind host (default 0.0.0.0)"
    )
    parser.add_argument("--port", type=int, default=8000, help="bind port")
    parser.add_argument(
        "--reload", action="store_true", help="auto-reload on code changes"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="debug logging for the fetcher"
    )
    args = parser.parse_args()

    import logging

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    import uvicorn

    uvicorn.run("garmin_fetch.server.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
