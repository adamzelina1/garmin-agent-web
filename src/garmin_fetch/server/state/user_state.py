"""Per-user agent state (session, athlete-written texts, trace) in ``user_state``.

The web agent keeps its conversation history, athlete-written texts and
tool-call trace as rows in the ``user_state`` table (``user_id`` + ``key`` + ``value``),
scoped by the same Row-Level Security as every data table, so each account
reads and writes only its own rows. Nothing user-facing is stored on disk.

Connections come from a shared pool and set ``app.user_id`` per transaction
(the ``true`` flag makes ``set_config`` transaction-scoped), exactly like the
read-only agent does, so RLS applies to every statement.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from ...db import open_pg_pool


_KEY_SESSION = "web_session"
_KEY_TRACE = "trace"

#: Length cap on each free-form text the athlete writes for the agent. Both go
#: into every turn's prompt.
_MAX_ATHLETE_TEXT = 4000
#: How many turns of tool-call trace are kept per user (newest win).
_MAX_TRACE_RECORDS = 200


class UserState:
    """Per-user key/value rows in ``user_state`` (RLS-scoped)."""

    def __init__(self, url: str) -> None:
        self._pool = open_pg_pool(url, min_size=1, max_size=4)

    def _set_user(self, conn: Any, user_id: int) -> None:
        conn.execute(
            "SELECT set_config('app.user_id', %s, true)", (str(user_id),)
        )

    def get(self, user_id: int, key: str) -> str | None:
        with self._pool.connection() as conn:
            self._set_user(conn, user_id)
            row = conn.execute(
                "SELECT value FROM user_state WHERE user_id = %s AND key = %s",
                (user_id, key),
            ).fetchone()
        return row["value"] if row else None

    def set(self, user_id: int, key: str, value: str) -> None:
        with self._pool.connection() as conn:
            self._set_user(conn, user_id)
            conn.execute(
                "INSERT INTO user_state (user_id, key, value, updated_at) "
                "VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (user_id, key) DO UPDATE SET "
                "value = EXCLUDED.value, updated_at = EXCLUDED.updated_at",
                (user_id, key, value, datetime.now(timezone.utc).isoformat()),
            )

    def delete(self, user_id: int, key: str) -> None:
        with self._pool.connection() as conn:
            self._set_user(conn, user_id)
            conn.execute(
                "DELETE FROM user_state WHERE user_id = %s AND key = %s",
                (user_id, key),
            )

    def get_session_messages(self, user_id: int) -> list[Any] | None:
        """Load the persisted conversation as pydantic-ai messages (or None)."""
        from pydantic_ai.messages import ModelMessagesTypeAdapter

        raw = self.get(user_id, _KEY_SESSION)
        if not raw:
            return None
        return ModelMessagesTypeAdapter.validate_json(raw)

    def set_session_messages(self, user_id: int, messages: list[Any]) -> None:
        """Persist the conversation as pydantic-ai message JSON under a stable key."""
        from pydantic_ai.messages import ModelMessagesTypeAdapter

        self.set(
            user_id,
            _KEY_SESSION,
            ModelMessagesTypeAdapter.dump_json(messages).decode("utf-8"),
        )

    def clear_session(self, user_id: int) -> None:
        """Drop the stored conversation so the next turn starts a fresh session."""
        self.delete(user_id, _KEY_SESSION)

    def user_ids(self) -> list[int]:
        """Every account id (``users`` is exempt from RLS)."""
        with self._pool.connection() as conn:
            rows = conn.execute("SELECT id FROM users ORDER BY id").fetchall()
        return [r["id"] for r in rows]

    def append_trace(self, user_id: int, record: dict[str, Any]) -> None:
        """Append one trace record to the user's stored trace list (JSON)."""
        raw = self.get(user_id, _KEY_TRACE)
        rows: list[dict[str, Any]] = []
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    rows = parsed
            except json.JSONDecodeError:
                rows = []
        rows.append(record)
        # The list is stored as one value and rewritten on every turn, so only
        # the most recent turns are kept.
        rows = rows[-_MAX_TRACE_RECORDS:]
        self.set(user_id, _KEY_TRACE, json.dumps(rows, ensure_ascii=False))

    def close(self) -> None:
        self._pool.close()


class _AthleteText:
    """One free-form text the athlete writes in Settings for the agent to read.

    Stored as plain text under ``key`` in the user's ``user_state`` rows; an
    empty value deletes the row. The agent never writes it.
    """

    key: str
    label: str

    def __init__(self, state: UserState, user_id: int) -> None:
        self._state = state
        self._user_id = user_id

    def get(self) -> str:
        return self._state.get(self._user_id, self.key) or ""

    @classmethod
    def clean(cls, text: str) -> str:
        """The text as it would be stored; raises ``ValueError`` if too long."""
        text = text.strip()
        if len(text) > _MAX_ATHLETE_TEXT:
            raise ValueError(
                f"{cls.label} can have at most {_MAX_ATHLETE_TEXT:,} characters"
            )
        return text

    def set(self, text: str) -> None:
        text = self.clean(text)
        if text:
            self._state.set(self._user_id, self.key, text)
        else:
            self._state.delete(self._user_id, self.key)


class PgPrinciples(_AthleteText):
    """Training principles: standing directives the agent must follow."""

    key = "training_principles"
    label = "Training principles"


class PgProfile(_AthleteText):
    """Athlete profile: background facts about the athlete ("I am vegan")."""

    key = "athlete_profile"
    label = "Athlete profile"
