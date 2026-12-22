"""``TrainingWorkoutStore``: per-account planned workouts (RLS-scoped)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from ...db import open_pg_pool
from ...fetcher import conn_utc_offset, user_today
from ...zone_pace import estimate_run_km, read_zone_paces, steps_minutes
from .training_rules import _activity_matches, _closest_activity
from .training_undo import drop_snapshot, lock_season
from .training_validation import (
    DONE_STATUSES,
    _build_set,
    _normalize_workout,
    _opt_int,
    _parse_steps,
    _require_steps,
    _workout_row,
)

#: Workout fields the step-derived totals depend on; a PATCH touching none of
#: them leaves the stored totals alone.
_TOTALS_INPUTS = frozenset({"activity_type", "steps", "distance_km"})


class TrainingWorkoutStore:
    """Per-account rows in the ``training_workout`` table (RLS-scoped).

    Like ``UserState``, connections come from a shared writer-role pool and set
    ``app.user_id`` per transaction, so Row-Level Security isolates every
    workout to its account.
    """

    def __init__(self, url: str | None = None, *, pool: Any | None = None) -> None:
        if pool is not None:
            self._pool = pool
            self._owns_pool = False
        else:
            self._pool = open_pg_pool(url, min_size=1, max_size=4)
            self._owns_pool = True

    def _set_user(self, conn: Any, user_id: int) -> None:
        conn.execute(
            "SELECT set_config('app.user_id', %s, true)", (str(user_id),)
        )

    def list(
        self,
        user_id: int,
        date_start: str | None = None,
        date_end: str | None = None,
    ) -> list[dict[str, Any]]:
        """All workouts, optionally bounded by inclusive planned_date range.

        A workout linked to a synced activity also carries ``actual``: that
        activity's headline numbers, for the calendar's planned-vs-actual line.
        """
        with self._pool.connection() as conn:
            self._set_user(conn, user_id)
            sql = (
                "SELECT w.*, a.distance_km AS act_distance_km, "
                "a.duration_hours AS act_duration_hours, a.avg_hr AS act_avg_hr "
                "FROM training_workout w LEFT JOIN activity_summaries a "
                "ON a.user_id = w.user_id "
                "AND a.activity_id = w.completed_activity_id "
                "WHERE w.user_id = %s"
            )
            params: list[Any] = [user_id]
            if date_start:
                sql += " AND w.planned_date >= %s"
                params.append(date_start)
            if date_end:
                sql += " AND w.planned_date <= %s"
                params.append(date_end)
            sql += " ORDER BY w.planned_date, w.id"
            rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = _workout_row(r)
            if r["completed_activity_id"] is not None and (
                r["act_distance_km"] is not None
                or r["act_duration_hours"] is not None
            ):
                hours = r["act_duration_hours"]
                d["actual"] = {
                    "distance_km": r["act_distance_km"],
                    "duration_min": round(hours * 60) if hours is not None else None,
                    "avg_hr": r["act_avg_hr"],
                }
            out.append(d)
        return out

    def get(self, user_id: int, workout_id: int) -> dict[str, Any] | None:
        """One workout (None when the id is unknown)."""
        with self._pool.connection() as conn:
            self._set_user(conn, user_id)
            row = conn.execute(
                "SELECT * FROM training_workout WHERE user_id = %s AND id = %s",
                (user_id, workout_id),
            ).fetchone()
        return _workout_row(row) if row else None

    def _create(
        self, conn: Any, user_id: int, data: dict[str, Any],
    ) -> dict[str, Any]:
        fields = _normalize_workout(data)
        totals = self._totals(
            conn, fields["activity_type"], fields.get("steps"), fields.get("distance_km"),
        )
        now = datetime.now(timezone.utc).isoformat()
        row = conn.execute(
            "INSERT INTO training_workout (user_id, planned_date, activity_type, "
            "title, description, duration_min, distance_km, "
            "target_hr_zone, steps, status, created_at, updated_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING *",
            (
                user_id, fields["planned_date"], fields["activity_type"],
                fields.get("title"), fields.get("description"),
                totals["duration_min"], totals["distance_km"],
                fields.get("target_hr_zone"),
                fields.get("steps"), fields.get("status") or "planned",
                now, now,
            ),
        ).fetchone()
        return _workout_row(row)

    @staticmethod
    def _totals(
        conn: Any, activity_type: str, steps_json: str | None, distance_km: float | None,
    ) -> dict[str, Any]:
        """A workout's totals from its steps: ``duration_min`` is always the
        steps' total time. A run's ``distance_km`` is always the steps'
        estimate (time / pace, HR-zone steps priced at the learned zone pace),
        NULL while a step can't be priced — never a typed value. Other sports
        keep the distance supplied with them."""
        steps = _parse_steps(steps_json)
        if activity_type == "run":
            distance_km = estimate_run_km(steps, read_zone_paces(conn))
        return {"duration_min": steps_minutes(steps), "distance_km": distance_km}

    def _derive_totals(self, conn: Any, row: Any) -> Any:
        """Re-derive a stored workout's totals (see :meth:`_totals`) after a
        PATCH. Returns the (possibly re-read) row."""
        totals = self._totals(conn, row["activity_type"], row["steps"], row["distance_km"])
        changed = {k: v for k, v in totals.items() if row[k] != v}
        if not changed:
            return row
        assigns = ", ".join(f"{k} = %s" for k in changed)
        return conn.execute(
            f"UPDATE training_workout SET {assigns} "
            "WHERE user_id = %s AND id = %s RETURNING *",
            (*changed.values(), row["user_id"], row["id"]),
        ).fetchone()

    def _update(self, conn: Any, old: Any, data: dict[str, Any]) -> dict[str, Any]:
        """Patch the stored workout ``old`` with the fields present in ``data``.

        Two things follow from the edit itself: a missed workout moved to today
        or later is ``planned`` again (even when the edit form sends its old
        status back), and one that is no longer done loses its link to the
        activity that completed it.
        """
        fields = _normalize_workout(data, partial=True)
        if not fields:
            return _workout_row(old)
        if (
            old["status"] == "missed"
            and fields.get("status", "missed") == "missed"
            and fields.get("planned_date", old["planned_date"]) != old["planned_date"]
            and fields["planned_date"] >= user_today(conn_utc_offset(conn)).isoformat()
        ):
            fields["status"] = "planned"
        if fields.get("status", old["status"]) not in DONE_STATUSES:
            fields["completed_activity_id"] = None
        assigns, params = _build_set(fields, datetime.now(timezone.utc).isoformat())
        row = conn.execute(
            f"UPDATE training_workout SET {assigns} "
            "WHERE user_id = %s AND id = %s RETURNING *",
            (*params, old["user_id"], old["id"]),
        ).fetchone()
        # Checked against the patched row; raising rolls the UPDATE back
        # with the transaction.
        if "steps" in fields or "activity_type" in fields:
            _require_steps(row["activity_type"], row["steps"])
        if _TOTALS_INPUTS & fields.keys():
            row = self._derive_totals(conn, row)
        return _workout_row(row)

    def _delete(self, conn: Any, user_id: int, workout_id: int) -> str | None:
        """Delete one workout; returns its planned date (None if unknown)."""
        row = conn.execute(
            "DELETE FROM training_workout WHERE user_id = %s AND id = %s "
            "RETURNING planned_date",
            (user_id, workout_id),
        ).fetchone()
        return row["planned_date"] if row else None

    def apply(
        self, user_id: int, spec: dict[str, Any], *, conn: Any | None = None
    ) -> dict[str, Any]:
        """Apply a batch workout edit (the agent's ``training`` workouts section).

        ``spec`` keys (both optional):
        - ``workouts`` (list): a dict with an ``id`` PATCHES that workout (only
          the supplied fields change); one without an ``id`` creates a workout.
        - ``delete_ids`` (list[int]): delete those workouts.

        The whole batch runs on ONE connection, so a bad row rolls the entire
        edit back. The caller (``TrainingStore``) snapshots the whole season
        before a deletion, restorable with ``{"undo": true}``. Returns the
        counts plus the ids that changed (``added_ids``/``updated_ids``) so the
        caller never has to re-read to learn what it touched, plus ``dates``
        (every planned date the edit touched, old and new).
        """
        if conn is not None:
            return self._apply(conn, user_id, spec)
        with self._pool.connection() as own:
            self._set_user(own, user_id)
            return self._apply(own, user_id, spec)

    def _apply(
        self, conn: Any, user_id: int, spec: dict[str, Any]
    ) -> dict[str, Any]:
        deleted = added = updated = 0
        added_ids: list[int] = []
        updated_ids: list[int] = []
        dates: set[str] = set()
        for wid in spec.get("delete_ids") or []:
            wid = _opt_int(wid, "delete_ids")
            if wid is None:
                raise ValueError("delete_ids must contain integer workout ids")
            gone = self._delete(conn, user_id, wid)
            if gone:
                deleted += 1
                dates.add(gone)
        for workout in spec.get("workouts") or []:
            if not isinstance(workout, dict):
                raise ValueError("each workout must be a JSON object")
            wid = workout.get("id")
            if wid is not None:
                wid = _opt_int(wid, "workout id")
                if wid is None:
                    raise ValueError("workout id must be an integer")
                old = conn.execute(
                    "SELECT * FROM training_workout WHERE user_id = %s AND id = %s",
                    (user_id, wid),
                ).fetchone()
                if old is None:
                    raise ValueError(f"workout id {wid} not found")
                row = self._update(conn, old, workout)
                dates.update((old["planned_date"], row["planned_date"]))
                updated += 1
                updated_ids.append(wid)
                continue
            row = self._create(conn, user_id, workout)
            dates.add(row["planned_date"])
            added += 1
            added_ids.append(row["id"])
        total = conn.execute(
            "SELECT count(*) AS n FROM training_workout WHERE user_id = %s",
            (user_id,),
        ).fetchone()["n"]
        return {
            "added": added,
            "updated": updated,
            "deleted": deleted,
            "total": total,
            "added_ids": added_ids,
            "updated_ids": updated_ids,
            "dates": sorted(dates),
        }

    def activities(
        self,
        user_id: int,
        date_start: str | None = None,
        date_end: str | None = None,
    ) -> list[dict[str, Any]]:
        """Synced activities whose ``start_date`` falls in the inclusive range.

        The unplanned counterpart to ``list``: lets the agent see what was
        actually done across a whole multi-week window, not just one week.
        """
        sql = (
            "SELECT activity_id, start_date, activity_type, distance_km, "
            "duration_hours FROM activity_summaries WHERE user_id = %s"
        )
        params: list[Any] = [user_id]
        if date_start:
            sql += " AND start_date >= %s"
            params.append(date_start)
        if date_end:
            sql += " AND start_date <= %s"
            params.append(date_end)
        sql += " ORDER BY start_date"
        with self._pool.connection() as conn:
            self._set_user(conn, user_id)
            rows = conn.execute(sql, params).fetchall()
        return [dict(a) for a in rows]

    def autocomplete(self, user_id: int) -> dict[str, int]:
        """Settle due workouts against the synced activities.

        Best-effort and idempotent. A planned or missed workout is matched to
        an activity of the same family on the planned day, then on the
        adjacent days (±1) — a long run logged the next morning still counts —
        and becomes ``completed``. Each activity completes at most one
        workout, and same-day matches take priority over the adjacent-day
        fallback (so an activity is never claimed by two workouts, nor
        borrowed from a day whose own workout still needs it). A planned
        workout still unmatched once its last matching day (planned + 1) is
        over becomes ``missed``; a later sync that brings its activity still
        completes it. Never un-completes and never touches a skipped one.
        Dead ``completed_activity_id`` links (an activity removed by a
        re-parse) are cleared first. Future workouts are never touched.
        Returns {"completed": n, "missed": n}.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._pool.connection() as conn:
            self._set_user(conn, user_id)
            lock_season(conn, user_id)
            # The user's date, not the UTC server's: west of UTC the server is
            # already on tomorrow in the evening, which would make tomorrow's
            # workout due and let today's run complete it.
            today = user_today(conn_utc_offset(conn)).isoformat()
            conn.execute(
                "UPDATE training_workout SET completed_activity_id = NULL, "
                "updated_at = %s WHERE user_id = %s "
                "AND completed_activity_id IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM activity_summaries a "
                "WHERE a.user_id = %s "
                "AND a.activity_id = training_workout.completed_activity_id)",
                (now, user_id, user_id),
            )
            workouts = conn.execute(
                "SELECT * FROM training_workout WHERE user_id = %s "
                "AND status IN ('planned', 'missed') "
                "ORDER BY planned_date, id",
                (user_id,),
            ).fetchall()
            if not workouts:
                return {"completed": 0, "missed": 0}
            lo = (
                date.fromisoformat(min(w["planned_date"] for w in workouts))
                - timedelta(days=1)
            ).isoformat()
            hi = (
                date.fromisoformat(max(w["planned_date"] for w in workouts))
                + timedelta(days=1)
            ).isoformat()
            acts = conn.execute(
                "SELECT activity_id, start_date, activity_type, distance_km, "
                "duration_hours FROM activity_summaries "
                "WHERE user_id = %s AND start_date >= %s AND start_date <= %s",
                (user_id, lo, hi),
            ).fetchall()
            by_date: dict[str, list[dict[str, Any]]] = {}
            for a in acts:
                by_date.setdefault(a["start_date"], []).append(a)
            updates: list[tuple[Any, str, int, int]] = []
            # Each synced activity may complete at most one workout across the
            # whole season, so seed ``used`` with the links already stored by
            # earlier autocomplete runs — otherwise a planned workout could be
            # satisfied by re-borrowing an activity that already completed
            # another one (e.g. today's run stealing yesterday's run). Exact
            # planned days are matched first across all workouts, then the
            # ±1-day fallback fills the still-unmatched ones, so an adjacent-day
            # borrow never steals an activity from the workout on its own day.
            used: set[Any] = {
                row["completed_activity_id"]
                for row in conn.execute(
                    "SELECT completed_activity_id FROM training_workout "
                    "WHERE user_id = %s AND completed_activity_id IS NOT NULL",
                    (user_id,),
                ).fetchall()
            }
            matched: set[int] = set()
            pending = [w for w in workouts if w["planned_date"] <= today]

            def _claim(workout: Any, day_acts: list[dict[str, Any]]) -> bool:
                candidates = [
                    a for a in day_acts
                    if a["activity_id"] not in used
                    and _activity_matches(workout["activity_type"], a["activity_type"])
                ]
                best = _closest_activity(candidates, workout)
                if best is None:
                    return False
                used.add(best["activity_id"])
                matched.add(workout["id"])
                updates.append((best["activity_id"], now, user_id, workout["id"]))
                return True

            for w in pending:
                _claim(w, by_date.get(w["planned_date"], []))
            for w in pending:
                if w["id"] in matched:
                    continue
                for offset in (-1, 1):
                    other = (
                        date.fromisoformat(w["planned_date"])
                        + timedelta(days=offset)
                    ).isoformat()
                    if _claim(w, by_date.get(other, [])):
                        break
            if updates:
                with conn.cursor() as cur:
                    cur.executemany(
                        "UPDATE training_workout SET status = 'completed', "
                        "completed_activity_id = %s, "
                        "updated_at = %s WHERE user_id = %s AND id = %s",
                        updates,
                    )
            # Planned + 1 is the last day an activity can still match, so a
            # workout is missed once that day is over too.
            cutoff = (date.fromisoformat(today) - timedelta(days=2)).isoformat()
            missed = [
                (now, user_id, w["id"]) for w in workouts
                if w["status"] == "planned" and w["id"] not in matched
                and w["planned_date"] <= cutoff
            ]
            if missed:
                with conn.cursor() as cur:
                    cur.executemany(
                        "UPDATE training_workout SET status = 'missed', "
                        "updated_at = %s WHERE user_id = %s AND id = %s",
                        missed,
                    )
            if updates or missed:
                drop_snapshot(conn, user_id)
        return {"completed": len(updates), "missed": len(missed)}

    def close(self) -> None:
        if self._owns_pool:
            self._pool.close()
