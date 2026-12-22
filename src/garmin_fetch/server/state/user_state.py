"""Per-user agent state (session, memory, principles, trace) in ``user_state``.

The web agent keeps its conversation history, long-term memory and tool-call
trace as rows in the ``user_state`` table (``user_id`` + ``key`` + ``value``),
scoped by the same Row-Level Security as every data table, so each account
reads and writes only its own rows. Nothing user-facing is stored on disk.

Connections come from a shared pool and set ``app.user_id`` per transaction
(the ``true`` flag makes ``set_config`` transaction-scoped), exactly like the
read-only agent does, so RLS applies to every statement.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Iterable, TypedDict

from ...db import open_pg_pool


_KEY_MEMORY = "memory"
_KEY_PRINCIPLES = "training_principles"
_KEY_SESSION = "web_session"
_KEY_TRACE = "trace"

_MAX_KEY = 80
_MAX_VALUE = 2000
#: Soft cap on the number of facts in the long-term profile. The whole profile
#: is injected into every turn, so growth is bounded: adding a new key past the
#: cap is rejected until the agent merges or forgets keys.
_MAX_FACTS = 40
#: Training principles are free-form markdown the athlete writes, so they get a
#: larger cap than a single memory value.
_MAX_PRINCIPLES = 4000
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


class MemoryFact(TypedDict):
    """One long-term fact: its text and the UTC date it was last saved."""

    value: str
    updated: str


class PgMemory:
    """DB-backed long-term memory implementing the agent's memory interface.

    Facts are stored as one JSON object ``{key: {value, updated}}`` under the
    ``memory`` key of the user's ``user_state`` row. ``updated`` is the ISO date
    the fact was last saved, so the agent can tell an old fact from a fresh one.
    Kept deliberately small: the whole profile is injected into every turn, so
    a soft cap (``max_facts``) forces consolidation rather than endless
    accumulation.

    The agent only ever changes named keys (:meth:`update`), so a fact it does
    not mention can never be dropped by accident; the whole-profile
    :meth:`replace` is the Settings editor's path.
    """

    #: Exposed so the agent (and its prompt) can gauge how full memory is and
    #: nudge consolidation before the hard cap turns into a tool error.
    max_facts = _MAX_FACTS

    def __init__(self, state: UserState, user_id: int) -> None:
        self._state = state
        self._user_id = user_id

    def _write(self, data: dict[str, MemoryFact]) -> None:
        self._state.set(
            self._user_id,
            _KEY_MEMORY,
            json.dumps(data, indent=2, ensure_ascii=False),
        )

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).date().isoformat()

    @staticmethod
    def _clean_values(values: dict[str, Any]) -> dict[str, str]:
        """Strip and validate a ``{key: value}`` batch; raises ``ValueError``."""
        if not isinstance(values, dict):
            raise ValueError("facts must be an object of {key: value}")
        clean: dict[str, str] = {}
        for key, value in values.items():
            key, value = str(key).strip(), str(value).strip()
            if not key or len(key) > _MAX_KEY:
                raise ValueError(
                    f"A fact's name must be 1 to {_MAX_KEY} characters long: {key[:_MAX_KEY]!r}"
                )
            if not value:
                raise ValueError(f"{key!r} has no text. Write the fact, or remove it.")
            if len(value) > _MAX_VALUE:
                raise ValueError(
                    f"{key!r} is too long: a fact can have at most {_MAX_VALUE:,} characters"
                )
            clean[key] = value
        return clean

    def get(self) -> dict[str, MemoryFact]:
        raw = self._state.get(self._user_id, _KEY_MEMORY)
        return json.loads(raw) if raw else {}

    def update(
        self, facts: dict[str, Any] | None = None, forget: Iterable[str] | None = None
    ) -> int:
        """Forget ``forget`` keys, then upsert ``facts``, in one write.

        Returns the new total. Every key to forget must exist. Saving a fact
        stamps it with today's date, even when the value is unchanged (it was
        just confirmed). Rejected if the result exceeds ``max_facts``, so
        merging two keys into one is a single call that both saves and forgets.
        """
        clean = self._clean_values(facts or {})
        drop = [str(k).strip() for k in (forget or [])]
        if not clean and not drop:
            raise ValueError("give facts to save and/or keys to forget")
        data = self.get()
        missing = [k for k in drop if k not in data]
        if missing:
            raise ValueError("no such key(s): " + ", ".join(missing))
        existing = set(data)
        for key in drop:
            del data[key]
        today = self._today()
        for key, value in clean.items():
            data[key] = {"value": value, "updated": today}
        if len(data) > _MAX_FACTS:
            # For the agent, which has to pick the keys to merge or forget.
            raise ValueError(
                f"memory is full ({_MAX_FACTS} facts max); merge overlapping keys "
                "(save the merged fact and forget the old keys in the same call) or "
                "forget stale ones before adding. Current keys: "
                + ", ".join(sorted(existing))
            )
        self._write(data)
        return len(data)

    @classmethod
    def clean_profile(cls, values: dict[str, Any]) -> dict[str, str]:
        """A whole ``{key: value}`` profile, validated; raises ``ValueError``."""
        clean = cls._clean_values(values)
        if len(clean) > _MAX_FACTS:
            raise ValueError(
                f"Memory can hold at most {_MAX_FACTS} facts, and this has "
                f"{len(clean)}. Merge or remove some, then save again."
            )
        return clean

    def replace(self, values: dict[str, Any]) -> int:
        """Overwrite the whole profile from ``{key: value}``; returns the count.

        The Settings editor's save. A fact whose value is unchanged keeps its
        date; new or edited ones are stamped today. Rejected past the cap.
        """
        clean = self.clean_profile(values)
        old = self.get()
        today = self._today()
        self._write({
            key: old[key] if key in old and old[key]["value"] == value
            else {"value": value, "updated": today}
            for key, value in clean.items()
        })
        return len(clean)


class PgPrinciples:
    """DB-backed training principles: the athlete's own standing directives.

    Deliberately *not* the same thing as memory. Memory holds facts the agent
    records itself and injects as background context; principles are authored by
    the athlete in Settings and injected as authoritative coaching guidance the
    agent must follow. Stored as plain text under the ``training_principles`` key
    of the user's ``user_state`` row; an empty value deletes the row.
    """

    def __init__(self, state: UserState, user_id: int) -> None:
        self._state = state
        self._user_id = user_id

    def get(self) -> str:
        return (self._state.get(self._user_id, _KEY_PRINCIPLES) or "").strip()

    @staticmethod
    def clean(text: str) -> str:
        """The text as it would be stored; raises ``ValueError`` if too long."""
        text = text.strip()
        if len(text) > _MAX_PRINCIPLES:
            raise ValueError(
                f"Training principles can have at most {_MAX_PRINCIPLES:,} characters"
            )
        return text

    def set(self, text: str) -> None:
        text = self.clean(text)
        if text:
            self._state.set(self._user_id, _KEY_PRINCIPLES, text)
        else:
            self._state.delete(self._user_id, _KEY_PRINCIPLES)
