# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Postgres-backed, multi-user Garmin Connect fetcher + FastAPI server (JWT auth, background sync worker, read-only Pydantic AI agent, same-origin JS frontend in `src/garmin_fetch/server/static/index.html`). Python 3.14, `uv` only. Developed on **Windows**.

## Commands

```sh
uv sync                              # install deps
docker compose up -d --build         # Postgres (garmin-db) + server image; .env must exist first (see .env.example)
uv run garmin-server --port 8000     # run the API/UI locally against the containerised DB
uv run garmin-fetch --parse --full   # full re-parse for GARMIN_LOCAL_USER_ID (CLI syncs use that account's stored login, via SyncManager.sync_user)
uv run garmin-ask "avg sleep last week?"   # ask the agent locally
uv run garmin-trace --failures --all-users --since <date>   # failed tool calls grouped by tool + error pattern
uv add <pkg>                         # add a dependency
```

There is no test suite. Lint with `uvx ruff check src` (config in `pyproject.toml`: real errors only — syntax, undefined names, unused imports). The project is deliberately test-free — use ephemeral one-off scripts in the scratchpad if you need to verify something. There is also deliberately **no migration/backfill logic in the codebase**; `create_schema` is idempotent and that is all. When a change leaves old data behind, clean it up with a temporary one-time script (scratchpad, run once, never committed).

## No Legacy Guards or Backward-Compatibility Shims

- Always write code that reflects the current, canonical state of the codebase.
- Assume a clean cutover for all changes: update all callers, types, and references directly, and delete superseded code cleanly.
- Never add defensive fallbacks, adapters, dual-format checks, or migration guards for previous code behavior or old data shapes (e.g., avoid `newProp ?? oldProp`, deprecated parameter overloads, or runtime checks for legacy formats).
- Only write migration or backward-compatibility logic into the codebase if I explicitly ask for it. A temporary one-time script that migrates or cleans up existing data is fine and expected: propose it with the change, then run it once outside the codebase.

## Reading the database (important)

Every data table is RLS-scoped by `user_id` via `current_setting('app.user_id')`, so a plain connection sees **zero rows**. Set the session user first:

```python
import psycopg
c = psycopg.connect("postgresql://garmin_app:garmin_app@localhost:5432/garmin")
c.execute("SELECT set_config('app.user_id','1',false)")   # id passed as text
```

An empty result almost always means a wrong/unset `app.user_id`, not an empty DB. Roles: `garmin_app` (owner/writer, used at runtime), `garmin_readonly` (SELECT-only agent role, real REVOKEs), `garmin` (superuser, bypasses RLS — only for role bootstrap via `GARMIN_ADMIN_DB_URL`; never use at runtime). DSNs live in `.env` (gitignored; never print secrets).

## Architecture

Data flow: Garmin Connect → sync worker → raw JSON in `metrics`/`activities` (source of truth) → `parser.py` → typed projection tables (`daily_metrics`, `activity_summaries`, `activity_detail_series`, `activity_splits`, …) → `derived.py` computes `derived_metrics` (ACWR, run ACWR, cadence drift, learned pace per HR zone from `zone_pace.py`) once per sync, replaced wholesale. Planned workouts' `duration_min` is computed from their steps and a run's `distance_km` is always an estimate from those steps at the zone paces (never typed in; NULL while a step can't be priced), priced on save and re-priced for still-planned runs on every sync when the paces are rebuilt (`zone_pace.reprice_planned_runs`). Volume is planned in minutes only: a week's target is `training_week.duration_min` and km is shown as an estimate. UI and agent read the same derived values.

- `db.py` — `Database(url, user_id=...)` is bound to one user; `merge_daily` auto-creates columns on demand; `prune_dates_before` / `prune_excluded_types` apply config changes retroactively on the next config-driven full sync (explicit `--range`/`--type` syncs never prune). `parser.TYPE_COLUMNS` maps each data type to the `daily_metrics` columns it may write.
- `fetcher.py` — `sync_data(...)`; never prompts for MFA; the `widget+cffi` login strategy is always skipped (falsely reports "MFA required" during Cloudflare/429 windows). Also refreshes the stored weather forecast (`refresh_weather_forecast`); `/weather` only reads the table. The container runs in UTC, so "today" and "is this day finished" use the user's offset read from their own data (`user_utc_offset`), never `date.today()`. A stored day is re-fetched only when a device has uploaded since (`last_upload`, `_stale_dates`): a day that is over is not complete until the watch uploads after it, so never treat "fetched after midnight" as final. The marker is per data type (`refetch_from:<type>` in `sync_state`), an upload counts as captured only 15 min after it arrived, the last 3 days are swept once a day, and 14 days is the furthest back. Scheduled syncs pass `uploads_only`; a sync the user starts always re-fetches today and yesterday. Profile snapshots (zones, race predictions, gear, devices) refresh on the first sync of the user's day only, each independently (`profile_fetched_on:<name>` in `sync_state`): one that fails is logged and retried next sync, and only a rate limit or rejected login ends the sync. When fetching ends early, `sync_data` still parses what was stored before it raises, so the worker's backoff applies but no download is wasted. Activities in the rolling window are re-compared with Garmin's list each sync: changed ones are re-stored, ones deleted on Garmin are removed. Parse passes write in one `db.batch()` transaction.
- `ask.py` — the agent. Read-only via `garmin_readonly`; a statement gate (SELECT/WITH/EXPLAIN, `_BLOCKED_FUNCTIONS`) plus an `_ALLOWED_TABLES` regex as a second layer. `ReadOnlyDB` binds the user with `SET LOCAL app.user_id` (never `set_config`) and a 20 s `statement_timeout`; the server passes it one shared pool. Tools include `run_sql`, fast helpers (`get_day_summary`, `get_metric_trend`, `get_recent_activities`), `chart`, `weather`, and training tools. Agent writes to plan/session go through app stores, never the read-only connection. Prompt bullets for plan/goal tools are only emitted when those stores are passed to `build_agent`. Tool outputs are sanitized before storing to avoid context bloat; `/ask` streams over SSE as the text arrives (`chat_format.AnswerStream` holds back half-written tags); text that turns out to precede a tool call is taken back with a `narration` event and shown as the status line. DeepSeek sometimes writes a tool call into its reply text (`<weather lat='…'</｜｜DSML｜｜ parameter>…`) instead of calling it: `chat_format.strip_leaked_tool_call` cuts that markup from streamed, final and stored text, and an output validator in `build_agent` sends the model back once to make the call for real. The model sees each user message behind the local time it was sent (`_stamp_history`), added on the way out and never stored.
- Training model: three tables that only line up by date, no ids linking them. `training_goal` is ONE row per account (keyed by `user_id`, no id): the event, plus `start_date`/`target_date` that number the season's weeks ("12 of 31"). `training_week` is one required minutes target (+ `is_deload`) per Monday, keyed `(user_id, week_start)`, independent of the goal (deleting the goal keeps weeks and workouts). `training_workout` rows carry `status` (`skipped` is a deliberate drop; `missed` is set by the sync's autocomplete once planned + 1 day has passed unmatched, and still turns `completed` if the activity syncs later), a headline `target_hr_zone` (shown on the plan card) and steps, one entry per rep, each with its own HR zone as the only intensity target (no pace, power or easy/hard labels anywhere). A `strides` step is the exception: one step for the whole block, recoveries included, with the reps in its label, no HR zone, and its km priced at the Z1 pace. Week resolution and coverage live in one place (`TrainingAnchorStore.resolve` / `coverage_range`), shared by the API and the agent's `training` tool. Every plan write — agent and UI routes alike — goes through `TrainingStore.apply`. Undo is a single season-wide snapshot stored in `user_state` (`training_undo.py`), dropped by the next change to the plan (another edit, or a sync that completes or misses a workout) so restoring it never loses newer changes. Workout updates are id-keyed partial PATCHes.
- `server/` — `app.py` (`create_app(cfg)`, all routes; an `/ask` turn is its own task, one per account in `app.state.turns`, so it finishes and saves when the client disconnects and only `/ask/stop`, a new chat or the 10-minute limit ends it; every turn is traced, unfinished ones with an `error`), `auth.py` (UserStore, bcrypt, JWT; signup logs into Garmin once to verify creds and handles the two-step MFA challenge via `/auth/register/mfa`), `crypto.py` (AES-GCM for creds/tokens), `sync_worker.py` (thread pool + APScheduler cron; an account's first sync picks its own start date, the first day of its Garmin history but at most 12 months back, and saves it (`_first_start`); per-account exponential backoff via `rate_limit_until`, 30 min ×2^n capped at 8 h, ban detection jumps to 8 h), `state/` (package: `user_state.py` agent session/trace in `user_state`, plus the two free texts the athlete writes in Settings and the agent only reads: `PgProfile` (background facts) and `PgPrinciples` (directives); `training_*.py` the season — `training_store.TrainingStore.apply` is the single transactional writer, `training_rules` holds the pure week/goal-matching rules), `geocode.py`, `setup_db.py` (role bootstrap).
- Config: `config.py` + `.env` (see `.env.example`); LLM provider is server-wide (`LLM_*`), per-account settings live in the `users` table.

## Security invariants

RLS is the security boundary: every data table has `user_id` as PK prefix, `FORCE ROW LEVEL SECURITY`, and a `user_isolation` policy; `users` is exempt. Preserve this when adding tables (new agent-visible tables also need a `garmin_readonly` GRANT and an `_ALLOWED_TABLES` entry).

RLS keys off the `app.user_id` setting, so `garmin_readonly` must never be able to change it: `setup_db.ensure_roles` revokes `EXECUTE` on `set_config` from PUBLIC (granting it back to `garmin_app` only) and the server refuses to start if the agent role can still call it. Any code that runs SQL as the agent role must set the user with `SET LOCAL`, not `set_config`.

## Deployment

**Pushing to `main` deploys to production within 5 minutes**, so do risky work on a branch. Production is a home Ubuntu server reached as `ssh zeldoserver`; the checkout is `/opt/garmin/garmin_agent`. This repo is public: keep hostnames, IPs and secrets out of it (they live in the server's `.env` and `/etc/duckdns/`).

Everything server-side is in `deploy/`:

- `docker-compose.prod.yml` layers the production stack on `docker-compose.yml`: `restart` for `db`, `FORWARDED_ALLOW_IPS` for `server` (so rate limits see real client IPs; only safe while port 8000 stays LAN-only) and a Caddy container that terminates HTTPS for `GARMIN_DOMAIN` (`caddy/Caddyfile`, Let's Encrypt, certs in the `caddy_data` volume). It is active only where `.env` sets `COMPOSE_FILE=docker-compose.yml:deploy/docker-compose.prod.yml`, so local dev is unaffected.
- `garmin-deploy.sh` runs every 5 minutes (`systemd/garmin-deploy.timer`, as the deploy user in the docker group, from the checkout): fetches `origin/main`, resets to it, builds while the old container serves, health-checks `:8000` and rolls back to the previous commit on failure, then skips the failed commit until a newer one is pushed (a failed build is retried instead). Run now: `ssh zeldoserver garmin-deploy` (`--force` to rebuild). Logs: `journalctl -u garmin-deploy`. It is wrapped in a function because the reset rewrites it while it runs.
- `duckdns/duckdns-update` (root, `duckdns.timer`, every 5 minutes) keeps the DuckDNS name on the current home IP; subdomain and token are in `/etc/duckdns/`.
- `install.sh` (idempotent, `sudo`) sets up a fresh server or re-applies `deploy/systemd/` and `deploy/duckdns/` changes, which a deploy alone does not install; `garmin-deploy` prints a reminder when they change. It lists the hand-made parts: `.env`, `GARMIN_DOMAIN`, the DuckDNS token, router forwarding of 80/443.
