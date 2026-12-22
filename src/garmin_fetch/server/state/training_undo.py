"""The one season-wide undo snapshot, kept as a ``user_state`` row.

It lives in the existing per-user key/value table, so it stays in the same RLS
scope and is written inside the editing transaction, with no extra table.

A snapshot is only kept while the season is still as the snapshotted edit left
it: restoring replaces the whole season, so it would also throw away anything
written since. Every later change to the plan therefore drops it (a run's
re-estimated ``distance_km`` does not count: the next sync estimates it again).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

_SNAPSHOT_KEY = "season_undo"


def lock_season(conn: Any, user_id: int) -> None:
    """Let one transaction at a time write this user's season, so a snapshot
    can never miss an edit that was still being committed next to it."""
    conn.execute(
        "SELECT pg_advisory_xact_lock(hashtext(%s))", (f"{_SNAPSHOT_KEY}:{user_id}",)
    )


def write_snapshot(conn: Any, user_id: int, payload: Any) -> None:
    """Store (replace) the season undo snapshot."""
    conn.execute(
        "INSERT INTO user_state (user_id, key, value, updated_at) "
        "VALUES (%s, %s, %s, %s) "
        "ON CONFLICT (user_id, key) DO UPDATE SET "
        "value = EXCLUDED.value, updated_at = EXCLUDED.updated_at",
        (
            user_id, _SNAPSHOT_KEY, json.dumps(payload, default=str),
            datetime.now(timezone.utc).isoformat(),
        ),
    )


def read_snapshot(conn: Any, user_id: int) -> Any | None:
    """Load the stored season undo snapshot (None when absent)."""
    row = conn.execute(
        "SELECT value FROM user_state WHERE user_id = %s AND key = %s",
        (user_id, _SNAPSHOT_KEY),
    ).fetchone()
    return json.loads(row["value"]) if row else None


def drop_snapshot(conn: Any, user_id: int) -> None:
    """Forget the snapshot: the season has moved on, or it was just restored."""
    conn.execute(
        "DELETE FROM user_state WHERE user_id = %s AND key = %s",
        (user_id, _SNAPSHOT_KEY),
    )
