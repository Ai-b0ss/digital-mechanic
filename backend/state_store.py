"""Transactional SQLite WAL state store for sessions, drafts, submissions, and attempts."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from config.settings import Settings
from contracts.models import (
    AttemptRecord,
    ChatMessage,
    ChatSession,
    DiagnosisStatus,
    MLDiagnosis,
    OperatorSession,
    SessionState,
    StructuredDiagnosticSections,
    SubmissionRecord,
    SubmissionStatus,
    TicketDraft,
    TicketReference,
    VehicleSessionContext,
    is_transition_allowed,
)
from contracts.ports import StateStorePort

SCHEMA_DDL: str = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    chat_id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL CHECK (state IN (
        'IDLE','SELECTED','FETCHING_DIAGNOSIS','NORMAL','RECORDING_FAILURE',
        'DIAGNOSED_ANOMALY','DRAFT_READY','NEEDS_ACK','INSUFFICIENT_EVIDENCE',
        'SUBMITTING','SUBMITTED','SUBMIT_FAILED','SUBMIT_UNKNOWN',
        'SERVICE_ERROR','CANCELLED','CLOSED'
    )),
    context_version INTEGER NOT NULL DEFAULT 1 CHECK (context_version >= 1),
    vehicle_id TEXT,
    session_id TEXT,
    engine_model TEXT,
    active_draft_id TEXT,
    diagnosis_json TEXT,
    owner_id TEXT,
    conversation_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL REFERENCES chat_sessions(chat_id),
    context_version INTEGER NOT NULL DEFAULT 1 CHECK (context_version >= 1),
    role TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
    content TEXT NOT NULL,
    sections_json TEXT,
    cited_pages_json TEXT NOT NULL DEFAULT '[]',
    correlation_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    vehicle_id TEXT,
    session_id TEXT,
    conversation_id TEXT,
    origin_context_version INTEGER
);

CREATE TABLE IF NOT EXISTS operator_sessions (
    operator_session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    cookie_hash TEXT NOT NULL UNIQUE,
    active_chat_id TEXT REFERENCES chat_sessions(chat_id),
    created_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT
);

CREATE TABLE IF NOT EXISTS vehicle_contexts (
    conversation_id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    chat_id TEXT NOT NULL REFERENCES chat_sessions(chat_id),
    vehicle_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    engine_model TEXT,
    state TEXT NOT NULL CHECK (state IN (
        'IDLE','SELECTED','FETCHING_DIAGNOSIS','NORMAL','RECORDING_FAILURE',
        'DIAGNOSED_ANOMALY','DRAFT_READY','NEEDS_ACK','INSUFFICIENT_EVIDENCE',
        'SUBMITTING','SUBMITTED','SUBMIT_FAILED','SUBMIT_UNKNOWN',
        'SERVICE_ERROR','CANCELLED','CLOSED'
    )),
    diagnosis_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_active_at TEXT NOT NULL,
    UNIQUE(scope_key, vehicle_id, session_id)
);

CREATE TABLE IF NOT EXISTS ticket_drafts (
    draft_id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chat_sessions(chat_id),
    vehicle_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    context_version INTEGER NOT NULL DEFAULT 1 CHECK (context_version >= 1),
    anomaly_type TEXT NOT NULL,
    draft_version INTEGER NOT NULL DEFAULT 1 CHECK (draft_version >= 1),
    version_hash TEXT NOT NULL,
    urgency TEXT NOT NULL CHECK (urgency IN ('low','medium','high')),
    can_submit INTEGER NOT NULL CHECK (can_submit IN (0,1)),
    requires_ack INTEGER NOT NULL CHECK (requires_ack IN (0,1)),
    inspection_acknowledged INTEGER NOT NULL CHECK (inspection_acknowledged IN (0,1)),
    human_edited INTEGER NOT NULL DEFAULT 0 CHECK (human_edited IN (0,1)),
    draft_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ticket_submissions (
    submission_id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chat_sessions(chat_id),
    draft_id TEXT NOT NULL REFERENCES ticket_drafts(draft_id),
    draft_version INTEGER NOT NULL CHECK (draft_version >= 1),
    version_hash TEXT NOT NULL,
    vehicle_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    lease_generation INTEGER NOT NULL DEFAULT 1 CHECK (lease_generation >= 1),
    status TEXT NOT NULL CHECK (status IN ('SUBMITTING','SUBMITTED','SUBMIT_FAILED','SUBMIT_UNKNOWN')),
    external_ticket_id TEXT,
    http_status INTEGER,
    error_code TEXT,
    payload_json TEXT NOT NULL,
    correlation_id TEXT NOT NULL,
    recovered_on_startup INTEGER NOT NULL DEFAULT 0 CHECK (recovered_on_startup IN (0,1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_submissions_vehicle_session_active_or_terminal
ON ticket_submissions(vehicle_id, session_id)
WHERE status IN ('SUBMITTING', 'SUBMITTED', 'SUBMIT_UNKNOWN');

CREATE UNIQUE INDEX IF NOT EXISTS uq_submissions_idempotency_key_active_or_terminal
ON ticket_submissions(idempotency_key)
WHERE status IN ('SUBMITTING', 'SUBMITTED', 'SUBMIT_UNKNOWN');

CREATE INDEX IF NOT EXISTS idx_chat_sessions_token_hash ON chat_sessions(token_hash);
CREATE INDEX IF NOT EXISTS idx_submissions_vehicle ON ticket_submissions(vehicle_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON chat_messages(chat_id, message_id);

CREATE TRIGGER IF NOT EXISTS trg_sessions_monotonic_cv
BEFORE UPDATE ON chat_sessions
WHEN NEW.context_version < OLD.context_version
BEGIN
    SELECT RAISE(ABORT, 'monotonic_context_version_violation');
END;

CREATE TRIGGER IF NOT EXISTS trg_drafts_monotonic_version
BEFORE UPDATE ON ticket_drafts
WHEN NEW.draft_version < OLD.draft_version
BEGIN
    SELECT RAISE(ABORT, 'monotonic_draft_version_violation');
END;

CREATE TRIGGER IF NOT EXISTS trg_submissions_terminal_immutable
BEFORE UPDATE ON ticket_submissions
WHEN OLD.status = 'SUBMITTED'
BEGIN
    SELECT RAISE(ABORT, 'submitted_ledger_immutable');
END;

CREATE TRIGGER IF NOT EXISTS trg_submissions_no_delete
BEFORE DELETE ON ticket_submissions
BEGIN
    SELECT RAISE(ABORT, 'ticket_submissions is append-only');
END;

CREATE TABLE IF NOT EXISTS llm_attempts (
    attempt_id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chat_sessions(chat_id),
    scenario_id TEXT NOT NULL,
    correlation_id TEXT NOT NULL,
    step_kind TEXT NOT NULL CHECK (step_kind IN (
        'ml_diagnosis','policy_gate','tool_selection','rag_search',
        'query_embedding','evidence_verification','answer_generation',
        'ticket_drafting','retry_correction','fallback_execution','toir_submission'
    )),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    embedding_tokens INTEGER,
    llm_cost_usd REAL,
    embedding_cost_usd REAL,
    usage_source TEXT NOT NULL DEFAULT 'unknown_missing' CHECK (usage_source IN (
        'provider_observed','lexical_zero','estimated','unknown_missing','unknown_invalid'
    )),
    accounting_complete INTEGER NOT NULL DEFAULT 0 CHECK (accounting_complete IN (0,1)),
    latency_ms INTEGER NOT NULL CHECK (latency_ms >= 0),
    succeeded INTEGER NOT NULL CHECK (succeeded IN (0,1)),
    error_code TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_attempts_scenario ON llm_attempts(scenario_id, created_at);

CREATE TABLE IF NOT EXISTS support_events (
    event_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    correlation_id TEXT NOT NULL,
    escalation_kind TEXT NOT NULL,
    route TEXT NOT NULL,
    chat_id TEXT,
    context_version INTEGER,
    vehicle_id TEXT,
    session_id TEXT,
    engine_model TEXT,
    engine_group TEXT,
    session_state TEXT,
    anomaly_type TEXT,
    event_json TEXT NOT NULL
);
"""

_POST_MIGRATION_DDL: str = """
CREATE INDEX IF NOT EXISTS idx_chat_sessions_owner ON chat_sessions(owner_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON chat_messages(conversation_id, message_id);
CREATE INDEX IF NOT EXISTS idx_messages_vehicle_session ON chat_messages(chat_id, vehicle_id, session_id, message_id);
CREATE INDEX IF NOT EXISTS idx_operator_sessions_cookie ON operator_sessions(cookie_hash);
CREATE INDEX IF NOT EXISTS idx_operator_sessions_user ON operator_sessions(user_id, last_seen_at);
CREATE INDEX IF NOT EXISTS idx_vehicle_contexts_scope ON vehicle_contexts(scope_key, last_active_at);
CREATE INDEX IF NOT EXISTS idx_vehicle_contexts_vehicle ON vehicle_contexts(vehicle_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_support_events_created ON support_events(timestamp, event_id);
"""

_MIGRATION_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("chat_sessions", "owner_id", "TEXT"),
    ("chat_sessions", "conversation_id", "TEXT"),
    ("chat_messages", "vehicle_id", "TEXT"),
    ("chat_messages", "session_id", "TEXT"),
    ("chat_messages", "conversation_id", "TEXT"),
    ("chat_messages", "origin_context_version", "INTEGER"),
)

_DEFAULT_OPERATOR_SESSION_TTL_S = 30 * 86400

_DRAFT_CONTENT_FIELDS: tuple[str, ...] = (
    "anomaly_type",
    "conclusion",
    "urgency",
    "urgency_rationale",
    "operations",
    "operation_evidence",
    "ml_fact_hash",
    "spare_parts",
    "references",
    "can_submit",
    "requires_ack",
    "evidence_gap",
)

_SUBMISSION_TO_SESSION_STATE: dict[SubmissionStatus, SessionState] = {
    SubmissionStatus.SUBMITTED: SessionState.SUBMITTED,
    SubmissionStatus.SUBMIT_FAILED: SessionState.SUBMIT_FAILED,
    SubmissionStatus.SUBMIT_UNKNOWN: SessionState.SUBMIT_UNKNOWN,
}


class StateStoreError(RuntimeError):
    """Base error raised by SQLiteStateStore operations."""


class StateStoreClosedError(StateStoreError):
    """Raised when an operation is attempted after close_all()."""


class SessionNotFoundError(StateStoreError):
    """Raised when a requested chat_id does not exist."""


class InvalidStateTransitionError(StateStoreError):
    """Raised when a conversation FSM transition is not permitted."""


class ContextVersionConflictError(StateStoreError):
    """Raised when an operation targets a stale context_version."""


class DraftNotFoundError(StateStoreError):
    """Raised when a requested draft_id does not exist in a chat."""


class DraftVersionConflictError(StateStoreError):
    """Raised on draft CAS version/hash mismatch or version integrity violation."""


class StaleDraftError(StateStoreError):
    """Raised when a persisted draft fails proof, ML hash, context, or index freshness checks."""


class SubmissionConflictError(StateStoreError):
    """Raised when submission uniqueness or eligibility blocks lock acquisition."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "DUPLICATE_SUBMISSION",
        existing_status: SubmissionStatus | None = None,
        existing_submission_id: str | None = None,
    ) -> None:
        self.code = code
        self.existing_status = existing_status
        self.existing_submission_id = existing_submission_id
        super().__init__(message)


class LeaseFencingError(StateStoreError):
    """Raised when finalizing a submission with a stale lease_generation or terminal status."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _utc_future_iso(seconds: int) -> str:
    return (datetime.now(UTC) + timedelta(seconds=max(60, int(seconds)))).isoformat().replace("+00:00", "Z")


def _scope_key_for(owner_id: str | None, chat_id: str) -> str:
    if isinstance(owner_id, str) and owner_id.strip():
        return f"user:{owner_id.strip()}"
    return f"chat:{chat_id}"


def _checkpoint_context_state(state: SessionState, *, has_diagnosis: bool) -> SessionState:
    """Map transient/unsubmitted-draft states to a clean durable resumable state (never restoring stale drafts)."""
    if state in {SessionState.DRAFT_READY, SessionState.NEEDS_ACK, SessionState.SUBMIT_FAILED}:
        return SessionState.DIAGNOSED_ANOMALY if has_diagnosis else SessionState.SELECTED
    if state == SessionState.FETCHING_DIAGNOSIS:
        return SessionState.CANCELLED
    if state in {SessionState.IDLE, SessionState.CLOSED}:
        return SessionState.SELECTED
    return state


def _migrate_legacy_columns(conn: sqlite3.Connection) -> None:
    """Safely add additive columns to pre-existing SQLite databases before creating new indexes."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at TEXT NOT NULL
        )
        """
    )
    now = _utc_now_iso()
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
        ("v1_base", now),
    )
    cache: dict[str, set[str]] = {}
    for table, column, col_def in _MIGRATION_COLUMNS:
        if table not in cache:
            cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
            cache[table] = {str(c["name"]) for c in cols}
        if column not in cache[table]:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")
            cache[table].add(column)
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (f"col:{table}.{column}", now),
            )


def _extract_references_from_sections(
    sections: StructuredDiagnosticSections | None,
) -> list[TicketReference]:
    if sections is None:
        return []
    refs: list[TicketReference] = []
    seen: set[TicketReference] = set()

    def _add(ref: TicketReference) -> None:
        if ref not in seen:
            seen.add(ref)
            refs.append(ref)

    for ref in sections.citations:
        _add(ref)
    for item in sections.manual_checks:
        for ref in item.references:
            _add(ref)
    for item in sections.manual_repair_actions:
        for ref in item.references:
            _add(ref)
    for conflict in sections.source_conflicts:
        _add(conflict.source_a)
        _add(conflict.source_b)
    return refs


def _extract_references_from_draft(draft: TicketDraft) -> list[TicketReference]:
    refs: list[TicketReference] = []
    seen: set[TicketReference] = set()

    def _add(ref: TicketReference) -> None:
        if ref not in seen:
            seen.add(ref)
            refs.append(ref)

    for ref in draft.references:
        _add(ref)
    for item in draft.operation_evidence:
        for ref in item.references:
            _add(ref)
    if (
        draft.urgency_rationale.explicit_dispatch_prohibition
        and draft.urgency_rationale.prohibition_reference is not None
    ):
        _add(draft.urgency_rationale.prohibition_reference)
    return refs


def _merge_cited_pages(
    explicit_pages: list[tuple[str, int]],
    sections: StructuredDiagnosticSections | None,
) -> list[tuple[str, int]]:
    merged: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for doc_id, page in explicit_pages:
        pair = (doc_id, int(page))
        if pair not in seen:
            seen.add(pair)
            merged.append(pair)
    for ref in _extract_references_from_sections(sections):
        pair = (ref.document_id, int(ref.pdf_page))
        if pair not in seen:
            seen.add(pair)
            merged.append(pair)
    return merged


class _SQLiteConnectionPool:
    """Thread-safe tracked connection pool enabling clean shutdown and Windows file unlink."""

    def __init__(
        self,
        db_path: Path,
        *,
        busy_timeout_ms: int = 5000,
        synchronous_mode: str = "NORMAL",
    ) -> None:
        normalized_sync = synchronous_mode.upper()
        if normalized_sync not in {"NORMAL", "FULL"}:
            raise ValueError(
                f"Unsupported synchronous_mode: {synchronous_mode!r}. Expected 'NORMAL' or 'FULL'."
            )
        self._db_path = db_path
        self._busy_timeout_ms = busy_timeout_ms
        self._synchronous_mode = normalized_sync
        self._lock = threading.Lock()
        self._idle: list[sqlite3.Connection] = []
        self._all: set[sqlite3.Connection] = set()
        self._closed = False

    def _open_connection(self, *, enable_wal: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self._db_path),
            timeout=self._busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
        if enable_wal:
            conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(f"PRAGMA synchronous = {self._synchronous_mode}")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def initialize(self, schema_ddl: str) -> None:
        conn = self._open_connection(enable_wal=True)
        with self._lock:
            self._all.add(conn)
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for statement in _split_sql_statements(schema_ddl):
                    conn.execute(statement)
                _migrate_legacy_columns(conn)
                for statement in _split_sql_statements(_POST_MIGRATION_DDL):
                    conn.execute(statement)
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        finally:
            with self._lock:
                if not self._closed:
                    self._idle.append(conn)
                else:
                    self._all.discard(conn)
                    conn.close()

    @contextmanager
    def borrow(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise StateStoreClosedError("SQLiteStateStore connection pool is closed")
            if self._idle:
                conn = self._idle.pop()
            else:
                conn = self._open_connection(enable_wal=False)
                self._all.add(conn)
        try:
            yield conn
        finally:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            with self._lock:
                if self._closed:
                    self._all.discard(conn)
                    try:
                        conn.close()
                    except sqlite3.Error:
                        pass
                else:
                    self._idle.append(conn)

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            conns = list(self._all)
            self._idle.clear()
            self._all.clear()

        if conns:
            # Flush WAL before closing handles so sidecar files release cleanly on Windows.
            try:
                conns[0].execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
        for conn in conns:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            try:
                conn.close()
            except sqlite3.Error:
                pass


def _split_sql_statements(ddl: str) -> list[str]:
    """Split SQL DDL containing trigger BEGIN ... END; blocks into executable statements."""
    statements: list[str] = []
    buffer: list[str] = []
    in_trigger = False
    for raw_line in ddl.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        upper = stripped.upper()
        if upper.startswith("CREATE TRIGGER"):
            in_trigger = True
        buffer.append(raw_line)
        if in_trigger:
            if upper == "END;":
                statements.append("\n".join(buffer))
                buffer.clear()
                in_trigger = False
        elif stripped.endswith(";"):
            statements.append("\n".join(buffer))
            buffer.clear()
    if buffer:
        remainder = "\n".join(buffer).strip()
        if remainder:
            statements.append(remainder)
    return statements


class SQLiteStateStore(StateStorePort):
    """SQLite WAL persistence store implementing StateStorePort."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        token_secret: str = "dev-only-change-me",
        busy_timeout_ms: int = 5000,
    ) -> None:
        if not isinstance(token_secret, str) or not token_secret:
            raise ValueError("token_secret must be a non-empty string")
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._token_secret_bytes = token_secret.encode("utf-8")
        self._pool = _SQLiteConnectionPool(self._db_path, busy_timeout_ms=busy_timeout_ms)
        self._pool.initialize(SCHEMA_DDL)

    @classmethod
    def from_settings(cls, settings: Settings) -> SQLiteStateStore:
        """Create a SQLiteStateStore configured from application Settings."""
        return cls(
            db_path=settings.dm_sqlite_path,
            token_secret=settings.dm_token_secret,
        )

    @property
    def db_path(self) -> Path:
        return self._db_path

    def __enter__(self) -> SQLiteStateStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close_all()

    @contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        with self._pool.borrow() as conn:
            yield conn

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._pool.borrow() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def _hash_token(self, raw_token: str) -> str:
        return hmac.new(
            self._token_secret_bytes,
            raw_token.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    @staticmethod
    def _row_to_chat_session(row: sqlite3.Row) -> ChatSession:
        return ChatSession(
            chat_id=str(row["chat_id"]),
            state=SessionState(str(row["state"])),
            context_version=int(row["context_version"]),
            vehicle_id=row["vehicle_id"],
            session_id=row["session_id"],
            engine_model=row["engine_model"],
            active_draft_id=row["active_draft_id"],
            owner_id=row["owner_id"],
            conversation_id=row["conversation_id"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    @staticmethod
    def _row_to_chat_message(row: sqlite3.Row) -> ChatMessage:
        sections_raw = row["sections_json"]
        sections = (
            StructuredDiagnosticSections.model_validate_json(sections_raw)
            if sections_raw is not None
            else None
        )
        cited_raw = json.loads(row["cited_pages_json"]) if row["cited_pages_json"] else []
        cited_pages = [(str(pair[0]), int(pair[1])) for pair in cited_raw]
        return ChatMessage(
            message_id=int(row["message_id"]),
            chat_id=str(row["chat_id"]),
            context_version=int(row["context_version"]),
            role=row["role"],
            content=str(row["content"]),
            sections=sections,
            cited_pages=cited_pages,
            correlation_id=str(row["correlation_id"]),
            created_at=str(row["created_at"]),
            vehicle_id=row["vehicle_id"],
            session_id=row["session_id"],
            conversation_id=row["conversation_id"],
        )

    @staticmethod
    def _row_to_operator_session(row: sqlite3.Row) -> OperatorSession:
        return OperatorSession(
            operator_session_id=str(row["operator_session_id"]),
            user_id=str(row["user_id"]),
            active_chat_id=row["active_chat_id"],
            created_at=str(row["created_at"]),
            last_seen_at=str(row["last_seen_at"]),
            expires_at=str(row["expires_at"]),
        )

    @staticmethod
    def _row_to_vehicle_context(
        conn: sqlite3.Connection,
        row: sqlite3.Row,
    ) -> VehicleSessionContext:
        conv_id = str(row["conversation_id"])
        msg_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM chat_messages WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()
        msg_count = int(msg_row["cnt"]) if msg_row is not None else 0

        scope_key = str(row["scope_key"])
        if scope_key.startswith("user:"):
            owner_id = scope_key[5:]
            sub_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM ticket_submissions ts
                JOIN chat_sessions cs ON cs.chat_id = ts.chat_id
                WHERE cs.owner_id = ? AND ts.vehicle_id = ? AND ts.session_id = ?
                  AND ts.status = 'SUBMITTED'
                """,
                (owner_id, str(row["vehicle_id"]), str(row["session_id"])),
            ).fetchone()
        else:
            sub_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM ticket_submissions
                WHERE chat_id = ? AND vehicle_id = ? AND session_id = ?
                  AND status = 'SUBMITTED'
                """,
                (str(row["chat_id"]), str(row["vehicle_id"]), str(row["session_id"])),
            ).fetchone()
        sub_count = int(sub_row["cnt"]) if sub_row is not None else 0

        diag_status: DiagnosisStatus | None = None
        anomaly_type: str | None = None
        anomaly_score: float | None = None
        diag_raw = row["diagnosis_json"]
        if diag_raw is not None:
            try:
                diag_obj = MLDiagnosis.model_validate_json(diag_raw)
                diag_status = diag_obj.status
                anomaly_type = diag_obj.anomaly_type
                anomaly_score = diag_obj.anomaly_score
            except ValidationError:
                pass

        return VehicleSessionContext(
            conversation_id=conv_id,
            scope_key=scope_key,
            chat_id=str(row["chat_id"]),
            vehicle_id=str(row["vehicle_id"]),
            session_id=str(row["session_id"]),
            engine_model=row["engine_model"],
            state=SessionState(str(row["state"])),
            has_diagnosis=diag_raw is not None,
            diagnosis_status=diag_status,
            anomaly_type=anomaly_type,
            anomaly_score=anomaly_score,
            message_count=msg_count,
            submitted_ticket_count=sub_count,
            last_active_at=str(row["last_active_at"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    @staticmethod
    def _sync_active_vehicle_context(
        conn: sqlite3.Connection,
        *,
        chat_id: str,
        now: str,
    ) -> str | None:
        """Mirror current active chat_sessions vehicle/session state into durable vehicle_contexts."""
        row = conn.execute(
            "SELECT * FROM chat_sessions WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        if row is None or row["vehicle_id"] is None or row["session_id"] is None:
            return None
        scope_key = _scope_key_for(row["owner_id"], chat_id)
        vid = str(row["vehicle_id"])
        sid = str(row["session_id"])
        cur_state = SessionState(str(row["state"]))
        diag_json = row["diagnosis_json"]
        durable_state = (
            SessionState.SUBMITTING
            if cur_state == SessionState.SUBMITTING
            else _checkpoint_context_state(cur_state, has_diagnosis=diag_json is not None)
        )
        conv_id = row["conversation_id"]
        existing = conn.execute(
            """
            SELECT conversation_id FROM vehicle_contexts
            WHERE scope_key = ? AND vehicle_id = ? AND session_id = ?
            """,
            (scope_key, vid, sid),
        ).fetchone()
        if conv_id is None:
            conv_id = (
                str(existing["conversation_id"])
                if existing is not None
                else f"vctx-{uuid.uuid4().hex[:16]}"
            )
            conn.execute(
                "UPDATE chat_sessions SET conversation_id = ? WHERE chat_id = ?",
                (conv_id, chat_id),
            )
        if existing is None:
            conn.execute(
                """
                INSERT INTO vehicle_contexts (
                    conversation_id, scope_key, chat_id, vehicle_id, session_id,
                    engine_model, state, diagnosis_json, created_at, updated_at, last_active_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conv_id,
                    scope_key,
                    chat_id,
                    vid,
                    sid,
                    row["engine_model"],
                    durable_state.value,
                    diag_json,
                    now,
                    now,
                    now,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE vehicle_contexts
                SET chat_id = ?,
                    engine_model = ?,
                    state = ?,
                    diagnosis_json = ?,
                    updated_at = ?,
                    last_active_at = ?
                WHERE scope_key = ? AND vehicle_id = ? AND session_id = ?
                """,
                (
                    chat_id,
                    row["engine_model"],
                    durable_state.value,
                    diag_json,
                    now,
                    now,
                    scope_key,
                    vid,
                    sid,
                ),
            )
        return str(conv_id)

    @staticmethod
    def _row_to_draft(row: sqlite3.Row) -> TicketDraft:
        try:
            draft = TicketDraft.model_validate_json(row["draft_json"])
        except ValidationError as exc:
            raise StaleDraftError(
                f"Persisted draft {row['draft_id']!r} failed proof validation: {exc}"
            ) from exc

        if (
            draft.draft_version != int(row["draft_version"])
            or draft.context_version != int(row["context_version"])
            or not hmac.compare_digest(draft.version_hash, str(row["version_hash"]))
            or not draft.verify_version_hash()
        ):
            raise StaleDraftError(
                f"Persisted draft {row['draft_id']!r} failed canonical hash integrity verification"
            )
        return draft

    @staticmethod
    def _row_to_submission(row: sqlite3.Row) -> SubmissionRecord:
        return SubmissionRecord(
            submission_id=str(row["submission_id"]),
            chat_id=str(row["chat_id"]),
            draft_id=str(row["draft_id"]),
            draft_version=int(row["draft_version"]),
            version_hash=str(row["version_hash"]),
            vehicle_id=str(row["vehicle_id"]),
            session_id=str(row["session_id"]),
            idempotency_key=str(row["idempotency_key"]),
            lease_generation=int(row["lease_generation"]),
            status=SubmissionStatus(str(row["status"])),
            external_ticket_id=row["external_ticket_id"],
            http_status=row["http_status"],
            error_code=row["error_code"],
            correlation_id=str(row["correlation_id"]),
            recovered_on_startup=bool(row["recovered_on_startup"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    @staticmethod
    def _row_to_attempt(row: sqlite3.Row) -> AttemptRecord:
        return AttemptRecord(
            attempt_id=str(row["attempt_id"]),
            chat_id=str(row["chat_id"]),
            scenario_id=str(row["scenario_id"]),
            correlation_id=str(row["correlation_id"]),
            step_kind=row["step_kind"],
            provider=str(row["provider"]),
            model=str(row["model"]),
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            embedding_tokens=row["embedding_tokens"],
            llm_cost_usd=row["llm_cost_usd"],
            embedding_cost_usd=row["embedding_cost_usd"],
            usage_source=row["usage_source"],
            accounting_complete=bool(row["accounting_complete"]),
            latency_ms=int(row["latency_ms"]),
            succeeded=bool(row["succeeded"]),
            error_code=row["error_code"],
            created_at=str(row["created_at"]),
        )

    def create_chat_session(self, *, owner_id: str | None = None) -> tuple[ChatSession, str]:
        """Create a new IDLE chat session and return (session, plaintext_token_once)."""
        return self._insert_chat_session(owner_id=owner_id)

    def create_owned_chat_session(self, owner_id: str) -> tuple[ChatSession, str]:
        """Create a new IDLE chat session explicitly owned by an authenticated operator."""
        return self._insert_chat_session(owner_id=owner_id)

    def _insert_chat_session(self, *, owner_id: str | None = None) -> tuple[ChatSession, str]:
        chat_id = f"chat-{uuid.uuid4().hex}"
        raw_token = secrets.token_urlsafe(32)
        token_hash = self._hash_token(raw_token)
        clean_owner = owner_id.strip() if isinstance(owner_id, str) and owner_id.strip() else None
        now = _utc_now_iso()

        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (
                    chat_id, token_hash, state, context_version,
                    vehicle_id, session_id, engine_model, active_draft_id,
                    diagnosis_json, owner_id, conversation_id, created_at, updated_at
                )
                VALUES (?, ?, ?, 1, NULL, NULL, NULL, NULL, NULL, ?, NULL, ?, ?)
                """,
                (chat_id, token_hash, SessionState.IDLE.value, clean_owner, now, now),
            )
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
        assert row is not None
        return self._row_to_chat_session(row), raw_token

    def create_operator_session(
        self,
        *,
        user_id: str | None = None,
        ttl_seconds: int = _DEFAULT_OPERATOR_SESSION_TTL_S,
    ) -> tuple[OperatorSession, ChatSession, str]:
        """Create an authenticated operator session + owned chat bound to an HttpOnly cookie secret."""
        resolved_user_id = (
            user_id.strip()
            if isinstance(user_id, str) and user_id.strip()
            else f"op-{uuid.uuid4().hex[:16]}"
        )
        op_session_id = f"ops-{uuid.uuid4().hex}"
        raw_cookie = secrets.token_urlsafe(32)
        cookie_hash = self._hash_token(f"opcookie:{raw_cookie}")

        chat_id = f"chat-{uuid.uuid4().hex}"
        internal_chat_token_hash = self._hash_token(secrets.token_urlsafe(32))
        now = _utc_now_iso()
        expires_at = _utc_future_iso(ttl_seconds)

        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (
                    chat_id, token_hash, state, context_version,
                    vehicle_id, session_id, engine_model, active_draft_id,
                    diagnosis_json, owner_id, conversation_id, created_at, updated_at
                )
                VALUES (?, ?, ?, 1, NULL, NULL, NULL, NULL, NULL, ?, NULL, ?, ?)
                """,
                (chat_id, internal_chat_token_hash, SessionState.IDLE.value, resolved_user_id, now, now),
            )
            conn.execute(
                """
                INSERT INTO operator_sessions (
                    operator_session_id, user_id, cookie_hash, active_chat_id,
                    created_at, last_seen_at, expires_at, revoked_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (op_session_id, resolved_user_id, cookie_hash, chat_id, now, now, expires_at),
            )
            chat_row = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            op_row = conn.execute(
                "SELECT * FROM operator_sessions WHERE operator_session_id = ?",
                (op_session_id,),
            ).fetchone()
        assert chat_row is not None and op_row is not None
        return self._row_to_operator_session(op_row), self._row_to_chat_session(chat_row), raw_cookie

    def authenticate_operator_cookie(self, raw_cookie: str) -> OperatorSession | None:
        """Verify an operator session cookie in constant time, rejecting expired or revoked sessions."""
        if not isinstance(raw_cookie, str) or not raw_cookie.strip():
            return None
        candidate_hash = self._hash_token(f"opcookie:{raw_cookie.strip()}")
        now = _utc_now_iso()
        with self._read_conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM operator_sessions
                WHERE cookie_hash = ?
                """,
                (candidate_hash,),
            ).fetchone()
        if row is None:
            hmac.compare_digest(candidate_hash, "0" * 64)
            return None
        if not hmac.compare_digest(str(row["cookie_hash"]), candidate_hash):
            return None
        if row["revoked_at"] is not None:
            return None
        if str(row["expires_at"]) <= now:
            return None
        return self._row_to_operator_session(row)

    def revoke_operator_cookie(self, raw_cookie: str) -> bool:
        """Revoke an operator session cookie immediately in SQLite."""
        if not isinstance(raw_cookie, str) or not raw_cookie.strip():
            return False
        candidate_hash = self._hash_token(f"opcookie:{raw_cookie.strip()}")
        now = _utc_now_iso()
        with self._write_tx() as conn:
            cursor = conn.execute(
                """
                UPDATE operator_sessions
                SET revoked_at = ?, last_seen_at = ?
                WHERE cookie_hash = ? AND revoked_at IS NULL
                """,
                (now, now, candidate_hash),
            )
            return cursor.rowcount > 0

    def set_operator_active_chat(self, operator_session_id: str, chat_id: str) -> None:
        """Update the operator session's active_chat_id after verifying ownership."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            op_row = conn.execute(
                "SELECT user_id FROM operator_sessions WHERE operator_session_id = ? AND revoked_at IS NULL",
                (operator_session_id,),
            ).fetchone()
            if op_row is None:
                raise SessionNotFoundError(f"Operator session not found: {operator_session_id!r}")
            chat_row = conn.execute(
                "SELECT owner_id FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if chat_row is None or chat_row["owner_id"] != op_row["user_id"]:
                raise SessionNotFoundError(f"Owned chat session not found: {chat_id!r}")
            conn.execute(
                """
                UPDATE operator_sessions
                SET active_chat_id = ?, last_seen_at = ?
                WHERE operator_session_id = ?
                """,
                (chat_id, now, operator_session_id),
            )

    def user_owns_chat(self, user_id: str, chat_id: str) -> bool:
        """Return True iff chat_id exists and is owned by user_id."""
        if not isinstance(user_id, str) or not user_id.strip() or not isinstance(chat_id, str) or not chat_id.strip():
            return False
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT owner_id FROM chat_sessions WHERE chat_id = ?",
                (chat_id.strip(),),
            ).fetchone()
        if row is None or row["owner_id"] is None:
            return False
        return hmac.compare_digest(str(row["owner_id"]), user_id.strip())

    def get_chat_owner(self, chat_id: str) -> str | None:
        """Return the owner_id for chat_id, or None for legacy unowned chats."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT owner_id FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
        return str(row["owner_id"]) if row is not None and row["owner_id"] is not None else None

    def list_user_chats(self, user_id: str) -> list[ChatSession]:
        """List all chats owned by user_id ordered by most recently updated."""
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_sessions
                WHERE owner_id = ?
                ORDER BY updated_at DESC, chat_id ASC
                """,
                (user_id,),
            ).fetchall()
        return [self._row_to_chat_session(row) for row in rows]

    def authenticate_token(self, raw_token: str) -> str | None:
        """Resolve chat_id from raw X-Chat-Token using constant-time HMAC-SHA256 verification."""
        if not isinstance(raw_token, str) or not raw_token:
            return None
        candidate_hash = self._hash_token(raw_token)
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT chat_id, token_hash FROM chat_sessions WHERE token_hash = ?",
                (candidate_hash,),
            ).fetchone()
        if row is None:
            hmac.compare_digest(candidate_hash, "0" * 64)
            return None
        if hmac.compare_digest(str(row["token_hash"]), candidate_hash):
            return str(row["chat_id"])
        return None

    def verify_chat_token(self, chat_id: str, raw_token: str) -> bool:
        """Verify that raw_token belongs to chat_id in constant time."""
        if (
            not isinstance(chat_id, str)
            or not chat_id.strip()
            or not isinstance(raw_token, str)
            or not raw_token
        ):
            return False
        candidate_hash = self._hash_token(raw_token)
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT token_hash FROM chat_sessions WHERE chat_id = ?",
                (chat_id.strip(),),
            ).fetchone()
        if row is None:
            hmac.compare_digest(candidate_hash, "0" * 64)
            return False
        return hmac.compare_digest(str(row["token_hash"]), candidate_hash)

    def get_chat_session(self, chat_id: str) -> ChatSession | None:
        """Fetch a persisted chat session by chat_id."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
        return self._row_to_chat_session(row) if row is not None else None

    def save_session_diagnosis(
        self,
        chat_id: str,
        *,
        expected_context_version: int,
        diagnosis: MLDiagnosis,
    ) -> None:
        """Persist the pinned MLDiagnosis snapshot for the current chat context_version."""
        now = _utc_now_iso()
        diagnosis_json = diagnosis.model_dump_json()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT state, context_version, vehicle_id, session_id FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if row is None:
                raise SessionNotFoundError(f"Chat session not found: {chat_id!r}")
            current_state = SessionState(str(row["state"]))
            if current_state in {SessionState.CANCELLED, SessionState.CLOSED}:
                raise InvalidStateTransitionError(
                    f"Cannot persist diagnosis into {current_state.value} session {chat_id!r}"
                )
            current_cv = int(row["context_version"])
            if current_cv != expected_context_version:
                raise ContextVersionConflictError(
                    f"Stale context_version for chat {chat_id!r}: expected {expected_context_version}, "
                    f"current {current_cv}"
                )
            if row["vehicle_id"] is not None and row["vehicle_id"] != diagnosis.vehicle_id:
                raise StaleDraftError(
                    f"Diagnosis vehicle_id {diagnosis.vehicle_id!r} does not match session vehicle "
                    f"{row['vehicle_id']!r}"
                )
            if row["session_id"] is not None and row["session_id"] != diagnosis.session_id:
                raise StaleDraftError(
                    f"Diagnosis session_id {diagnosis.session_id!r} does not match session "
                    f"{row['session_id']!r}"
                )
            conn.execute(
                """
                UPDATE chat_sessions
                SET diagnosis_json = ?, updated_at = ?
                WHERE chat_id = ? AND context_version = ?
                """,
                (diagnosis_json, now, chat_id, expected_context_version),
            )
            self._sync_active_vehicle_context(conn, chat_id=chat_id, now=now)

    def load_session_diagnosis(self, chat_id: str) -> MLDiagnosis | None:
        """Load the pinned MLDiagnosis snapshot for a chat session if present."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT diagnosis_json FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
        if row is None or row["diagnosis_json"] is None:
            return None
        return MLDiagnosis.model_validate_json(row["diagnosis_json"])

    def select_vehicle_context(
        self,
        chat_id: str,
        *,
        vehicle_id: str,
        session_id: str,
        engine_model: str,
        expected_context_version: int,
        reset: bool = False,
    ) -> tuple[ChatSession, bool]:
        """Atomically checkpoint the outgoing vehicle/session context and switch to or restore the target context.

        Always advances context_version monotonically and clears active_draft_id so stale unsubmitted
        drafts are never resurrected across switches while preserving past dialogue, citations, diagnosis,
        and submission status per (scope, vehicle_id, session_id).
        """
        now = _utc_now_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if row is None:
                raise SessionNotFoundError(f"Chat session not found: {chat_id!r}")

            current_state = SessionState(str(row["state"]))
            current_cv = int(row["context_version"])
            if current_cv != expected_context_version:
                raise ContextVersionConflictError(
                    f"Context version conflict for chat {chat_id!r}: expected {expected_context_version}, "
                    f"current {current_cv}"
                )
            if not is_transition_allowed(current_state, SessionState.SELECTED, context_switch=True):
                raise InvalidStateTransitionError(
                    f"Disallowed context switch from state {current_state.value}"
                )

            owner_id = row["owner_id"]
            scope_key = _scope_key_for(owner_id, chat_id)

            # 1. Checkpoint outgoing vehicle/session context (without preserving unsubmitted draft state).
            out_vid = row["vehicle_id"]
            out_sid = row["session_id"]
            if out_vid is not None and out_sid is not None:
                out_conv_id = row["conversation_id"]
                if out_conv_id is None:
                    existing_out = conn.execute(
                        """
                        SELECT conversation_id FROM vehicle_contexts
                        WHERE scope_key = ? AND vehicle_id = ? AND session_id = ?
                        """,
                        (scope_key, str(out_vid), str(out_sid)),
                    ).fetchone()
                    out_conv_id = (
                        str(existing_out["conversation_id"])
                        if existing_out is not None
                        else f"vctx-{uuid.uuid4().hex[:16]}"
                    )
                conn.execute(
                    """
                    UPDATE chat_messages
                    SET vehicle_id = COALESCE(vehicle_id, ?),
                        session_id = COALESCE(session_id, ?),
                        conversation_id = ?,
                        origin_context_version = COALESCE(origin_context_version, context_version)
                    WHERE chat_id = ? AND context_version = ? AND conversation_id IS NULL
                    """,
                    (str(out_vid), str(out_sid), out_conv_id, chat_id, current_cv),
                )
                out_diag_json = row["diagnosis_json"]
                out_durable_state = _checkpoint_context_state(
                    current_state,
                    has_diagnosis=out_diag_json is not None,
                )
                conn.execute(
                    """
                    INSERT INTO vehicle_contexts (
                        conversation_id, scope_key, chat_id, vehicle_id, session_id,
                        engine_model, state, diagnosis_json, created_at, updated_at, last_active_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope_key, vehicle_id, session_id) DO UPDATE SET
                        chat_id = excluded.chat_id,
                        engine_model = excluded.engine_model,
                        state = excluded.state,
                        diagnosis_json = excluded.diagnosis_json,
                        updated_at = excluded.updated_at,
                        last_active_at = excluded.last_active_at
                    """,
                    (
                        out_conv_id,
                        scope_key,
                        chat_id,
                        str(out_vid),
                        str(out_sid),
                        row["engine_model"],
                        out_durable_state.value,
                        out_diag_json,
                        now,
                        now,
                        now,
                    ),
                )

            # 2. Monotonically advance context_version and always drop any active unsubmitted draft.
            next_cv = current_cv + 1
            existing_target = conn.execute(
                """
                SELECT * FROM vehicle_contexts
                WHERE scope_key = ? AND vehicle_id = ? AND session_id = ?
                """,
                (scope_key, vehicle_id, session_id),
            ).fetchone()

            restored = False
            if existing_target is not None and not reset:
                restored = True
                target_conv_id = str(existing_target["conversation_id"])
                target_diag_json = existing_target["diagnosis_json"]
                target_state = _checkpoint_context_state(
                    SessionState(str(existing_target["state"])),
                    has_diagnosis=target_diag_json is not None,
                )
                # Reconcile terminal submission truth for this (scope, vehicle, session).
                if owner_id is not None:
                    sub_rows = conn.execute(
                        """
                        SELECT ts.status FROM ticket_submissions ts
                        JOIN chat_sessions cs ON cs.chat_id = ts.chat_id
                        WHERE cs.owner_id = ? AND ts.vehicle_id = ? AND ts.session_id = ?
                          AND ts.status IN ('SUBMITTED', 'SUBMIT_UNKNOWN')
                        """,
                        (str(owner_id), vehicle_id, session_id),
                    ).fetchall()
                else:
                    sub_rows = conn.execute(
                        """
                        SELECT status FROM ticket_submissions
                        WHERE chat_id = ? AND vehicle_id = ? AND session_id = ?
                          AND status IN ('SUBMITTED', 'SUBMIT_UNKNOWN')
                        """,
                        (chat_id, vehicle_id, session_id),
                    ).fetchall()
                sub_statuses = {str(r["status"]) for r in sub_rows}
                if SubmissionStatus.SUBMITTED.value in sub_statuses:
                    target_state = SessionState.SUBMITTED
                elif SubmissionStatus.SUBMIT_UNKNOWN.value in sub_statuses:
                    target_state = SessionState.SUBMIT_UNKNOWN

                # Rebind restored conversation messages to active (chat_id, next_cv) while keeping
                # ticket_drafts.context_version immutable so prior drafts stay permanently stale.
                conn.execute(
                    """
                    UPDATE chat_messages
                    SET chat_id = ?,
                        context_version = ?,
                        origin_context_version = COALESCE(origin_context_version, context_version)
                    WHERE conversation_id = ?
                    """,
                    (chat_id, next_cv, target_conv_id),
                )
                conn.execute(
                    """
                    UPDATE vehicle_contexts
                    SET chat_id = ?,
                        engine_model = ?,
                        state = ?,
                        updated_at = ?,
                        last_active_at = ?
                    WHERE conversation_id = ?
                    """,
                    (chat_id, engine_model, target_state.value, now, now, target_conv_id),
                )
            else:
                target_conv_id = f"vctx-{uuid.uuid4().hex[:16]}"
                target_state = SessionState.SELECTED
                target_diag_json = None
                if existing_target is not None:
                    conn.execute(
                        """
                        UPDATE vehicle_contexts
                        SET conversation_id = ?,
                            chat_id = ?,
                            engine_model = ?,
                            state = ?,
                            diagnosis_json = NULL,
                            updated_at = ?,
                            last_active_at = ?
                        WHERE scope_key = ? AND vehicle_id = ? AND session_id = ?
                        """,
                        (
                            target_conv_id,
                            chat_id,
                            engine_model,
                            target_state.value,
                            now,
                            now,
                            scope_key,
                            vehicle_id,
                            session_id,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO vehicle_contexts (
                            conversation_id, scope_key, chat_id, vehicle_id, session_id,
                            engine_model, state, diagnosis_json, created_at, updated_at, last_active_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                        """,
                        (
                            target_conv_id,
                            scope_key,
                            chat_id,
                            vehicle_id,
                            session_id,
                            engine_model,
                            target_state.value,
                            now,
                            now,
                            now,
                        ),
                    )

            conn.execute(
                """
                UPDATE chat_sessions
                SET state = ?,
                    context_version = ?,
                    vehicle_id = ?,
                    session_id = ?,
                    engine_model = ?,
                    active_draft_id = NULL,
                    diagnosis_json = ?,
                    conversation_id = ?,
                    updated_at = ?
                WHERE chat_id = ? AND context_version = ?
                """,
                (
                    target_state.value,
                    next_cv,
                    vehicle_id,
                    session_id,
                    engine_model,
                    target_diag_json,
                    target_conv_id,
                    now,
                    chat_id,
                    expected_context_version,
                ),
            )
            updated = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
        assert updated is not None
        return self._row_to_chat_session(updated), restored

    def transition_state(
        self,
        chat_id: str,
        new_state: SessionState,
        *,
        expected_context_version: int,
        increment_context: bool = False,
        vehicle_id: str | None = None,
        session_id: str | None = None,
        engine_model: str | None = None,
        active_draft_id: str | None = None,
    ) -> ChatSession:
        """Atomically transition a chat session state with FSM and context_version CAS checks."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if row is None:
                raise SessionNotFoundError(f"Chat session not found: {chat_id!r}")

            current_state = SessionState(str(row["state"]))
            current_cv = int(row["context_version"])
            if current_cv != expected_context_version:
                raise ContextVersionConflictError(
                    f"Context version conflict for chat {chat_id!r}: expected {expected_context_version}, "
                    f"current {current_cv}"
                )

            if not is_transition_allowed(
                current_state,
                new_state,
                context_switch=increment_context,
            ):
                raise InvalidStateTransitionError(
                    f"Disallowed transition {current_state.value} -> {new_state.value} "
                    f"(context_switch={increment_context})"
                )

            next_cv = current_cv + 1 if increment_context else current_cv
            if increment_context:
                next_vehicle_id = vehicle_id
                next_session_id = session_id
                next_engine_model = engine_model
                next_active_draft_id = active_draft_id
                next_diagnosis_json = None
                next_conversation_id: str | None = (
                    f"vctx-{uuid.uuid4().hex[:16]}"
                    if (vehicle_id is not None and session_id is not None)
                    else None
                )
            else:
                next_vehicle_id = vehicle_id if vehicle_id is not None else row["vehicle_id"]
                next_session_id = session_id if session_id is not None else row["session_id"]
                next_engine_model = engine_model if engine_model is not None else row["engine_model"]
                next_diagnosis_json = row["diagnosis_json"]
                next_conversation_id = row["conversation_id"]
                if active_draft_id == "":
                    next_active_draft_id = None
                elif active_draft_id is not None:
                    next_active_draft_id = active_draft_id
                elif new_state in {SessionState.INSUFFICIENT_EVIDENCE, SessionState.CLOSED}:
                    next_active_draft_id = None
                else:
                    next_active_draft_id = row["active_draft_id"]

            conn.execute(
                """
                UPDATE chat_sessions
                SET state = ?,
                    context_version = ?,
                    vehicle_id = ?,
                    session_id = ?,
                    engine_model = ?,
                    active_draft_id = ?,
                    diagnosis_json = ?,
                    conversation_id = ?,
                    updated_at = ?
                WHERE chat_id = ? AND context_version = ?
                """,
                (
                    new_state.value,
                    next_cv,
                    next_vehicle_id,
                    next_session_id,
                    next_engine_model,
                    next_active_draft_id,
                    next_diagnosis_json,
                    next_conversation_id,
                    now,
                    chat_id,
                    expected_context_version,
                ),
            )
            if not increment_context:
                self._sync_active_vehicle_context(conn, chat_id=chat_id, now=now)
            updated = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
        assert updated is not None
        return self._row_to_chat_session(updated)

    def append_message(self, chat_id: str, message: ChatMessage) -> ChatMessage:
        """Append a message bound to the active context_version and vehicle conversation_id."""
        if message.chat_id != chat_id:
            raise ValueError(
                f"ChatMessage.chat_id {message.chat_id!r} does not match target chat_id {chat_id!r}"
            )
        merged_pages = _merge_cited_pages(message.cited_pages, message.sections)
        sections_json = message.sections.model_dump_json() if message.sections is not None else None
        cited_pages_json = json.dumps(
            [[doc_id, page] for doc_id, page in merged_pages],
            ensure_ascii=False,
        )
        now = _utc_now_iso()

        with self._write_tx() as conn:
            row = conn.execute(
                """
                SELECT state, context_version, vehicle_id, session_id, conversation_id
                FROM chat_sessions WHERE chat_id = ?
                """,
                (chat_id,),
            ).fetchone()
            if row is None:
                raise SessionNotFoundError(f"Chat session not found: {chat_id!r}")
            current_state = SessionState(str(row["state"]))
            if current_state == SessionState.CLOSED or (
                current_state == SessionState.CANCELLED and message.role == "assistant"
            ):
                raise InvalidStateTransitionError(
                    f"Cannot append {message.role!r} message while session {chat_id!r} is "
                    f"{current_state.value}"
                )
            current_cv = int(row["context_version"])
            if message.context_version != current_cv:
                raise ContextVersionConflictError(
                    f"Cannot append message for stale context_version {message.context_version} "
                    f"(current {current_cv})"
                )

            if (
                message.vehicle_id is not None
                and row["vehicle_id"] is not None
                and message.vehicle_id != row["vehicle_id"]
            ):
                raise ContextVersionConflictError(
                    f"Message vehicle_id {message.vehicle_id!r} does not match active {row['vehicle_id']!r}"
                )
            if (
                message.session_id is not None
                and row["session_id"] is not None
                and message.session_id != row["session_id"]
            ):
                raise ContextVersionConflictError(
                    f"Message session_id {message.session_id!r} does not match active {row['session_id']!r}"
                )
            if (
                message.conversation_id is not None
                and row["conversation_id"] is not None
                and message.conversation_id != row["conversation_id"]
            ):
                raise ContextVersionConflictError(
                    f"Message conversation_id {message.conversation_id!r} does not match active "
                    f"{row['conversation_id']!r}"
                )

            msg_vid = message.vehicle_id if message.vehicle_id is not None else row["vehicle_id"]
            msg_sid = message.session_id if message.session_id is not None else row["session_id"]
            msg_conv_id = (
                message.conversation_id
                if message.conversation_id is not None
                else row["conversation_id"]
            )
            if msg_conv_id is None and msg_vid is not None and msg_sid is not None:
                msg_conv_id = self._sync_active_vehicle_context(conn, chat_id=chat_id, now=now)

            cursor = conn.execute(
                """
                INSERT INTO chat_messages (
                    chat_id, context_version, role, content,
                    sections_json, cited_pages_json, correlation_id, created_at,
                    vehicle_id, session_id, conversation_id, origin_context_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chat_id,
                    message.context_version,
                    message.role,
                    message.content,
                    sections_json,
                    cited_pages_json,
                    message.correlation_id,
                    message.created_at,
                    msg_vid,
                    msg_sid,
                    msg_conv_id,
                    message.context_version,
                ),
            )
            assigned_id = int(cast(int, cursor.lastrowid))
            if msg_conv_id is not None:
                conn.execute(
                    "UPDATE vehicle_contexts SET last_active_at = ?, updated_at = ? WHERE conversation_id = ?",
                    (now, now, msg_conv_id),
                )

        return message.model_copy(
            update={
                "message_id": assigned_id,
                "cited_pages": merged_pages,
                "vehicle_id": msg_vid,
                "session_id": msg_sid,
                "conversation_id": msg_conv_id,
            }
        )

    def list_messages(self, chat_id: str) -> list[ChatMessage]:
        """List persisted messages for the active vehicle/session conversation of chat_id ordered by message_id."""
        with self._read_conn() as conn:
            sess = conn.execute(
                "SELECT conversation_id FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            conv_id = sess["conversation_id"] if sess is not None else None
            if conv_id is not None:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE conversation_id = ? ORDER BY message_id ASC",
                    (str(conv_id),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE chat_id = ? ORDER BY message_id ASC",
                    (chat_id,),
                ).fetchall()
        return [self._row_to_chat_message(row) for row in rows]

    def list_session_citations(
        self,
        chat_id: str,
        *,
        context_version: int | None = None,
    ) -> list[TicketReference]:
        """Return the complete deduplicated set of cited TicketReferences for the active chat context."""
        refs: list[TicketReference] = []
        seen: set[TicketReference] = set()

        def _add(ref: TicketReference) -> None:
            if ref not in seen:
                seen.add(ref)
                refs.append(ref)

        with self._read_conn() as conn:
            sess = conn.execute(
                "SELECT conversation_id, context_version FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            conv_id = sess["conversation_id"] if sess is not None else None
            active_cv = int(sess["context_version"]) if sess is not None else None

            if conv_id is not None:
                if context_version is not None:
                    msg_rows = conn.execute(
                        """
                        SELECT sections_json FROM chat_messages
                        WHERE conversation_id = ? AND context_version = ? AND sections_json IS NOT NULL
                        ORDER BY message_id ASC
                        """,
                        (str(conv_id), context_version),
                    ).fetchall()
                else:
                    msg_rows = conn.execute(
                        """
                        SELECT sections_json FROM chat_messages
                        WHERE conversation_id = ? AND sections_json IS NOT NULL
                        ORDER BY message_id ASC
                        """,
                        (str(conv_id),),
                    ).fetchall()
                draft_cv = context_version if context_version is not None else active_cv
                if draft_cv is not None:
                    draft_rows = conn.execute(
                        """
                        SELECT draft_json FROM ticket_drafts
                        WHERE chat_id = ? AND context_version = ?
                        ORDER BY created_at ASC, draft_id ASC
                        """,
                        (chat_id, draft_cv),
                    ).fetchall()
                else:
                    draft_rows = []
            elif context_version is not None:
                msg_rows = conn.execute(
                    """
                    SELECT sections_json FROM chat_messages
                    WHERE chat_id = ? AND context_version = ? AND sections_json IS NOT NULL
                    ORDER BY message_id ASC
                    """,
                    (chat_id, context_version),
                ).fetchall()
                draft_rows = conn.execute(
                    """
                    SELECT draft_json FROM ticket_drafts
                    WHERE chat_id = ? AND context_version = ?
                    ORDER BY created_at ASC, draft_id ASC
                    """,
                    (chat_id, context_version),
                ).fetchall()
            else:
                msg_rows = conn.execute(
                    """
                    SELECT sections_json FROM chat_messages
                    WHERE chat_id = ? AND sections_json IS NOT NULL
                    ORDER BY message_id ASC
                    """,
                    (chat_id,),
                ).fetchall()
                draft_rows = conn.execute(
                    """
                    SELECT draft_json FROM ticket_drafts
                    WHERE chat_id = ?
                    ORDER BY created_at ASC, draft_id ASC
                    """,
                    (chat_id,),
                ).fetchall()

        for row in msg_rows:
            sections = StructuredDiagnosticSections.model_validate_json(row["sections_json"])
            for ref in _extract_references_from_sections(sections):
                _add(ref)

        for row in draft_rows:
            draft = TicketDraft.model_validate_json(row["draft_json"])
            for ref in _extract_references_from_draft(draft):
                _add(ref)

        return refs

    def is_page_cited_in_chat(self, chat_id: str, document_id: str, pdf_page: int) -> bool:
        """Return True iff (document_id, pdf_page) has been cited in the active context of chat_id."""
        if not isinstance(document_id, str) or not document_id.strip() or pdf_page < 1:
            return False
        target = (document_id.strip(), int(pdf_page))

        with self._read_conn() as conn:
            sess = conn.execute(
                "SELECT conversation_id, context_version FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            conv_id = sess["conversation_id"] if sess is not None else None
            active_cv = int(sess["context_version"]) if sess is not None else None

            if conv_id is not None:
                msg_rows = conn.execute(
                    "SELECT cited_pages_json, sections_json FROM chat_messages WHERE conversation_id = ?",
                    (str(conv_id),),
                ).fetchall()
                draft_rows = (
                    conn.execute(
                        "SELECT draft_json FROM ticket_drafts WHERE chat_id = ? AND context_version = ?",
                        (chat_id, active_cv),
                    ).fetchall()
                    if active_cv is not None
                    else []
                )
            else:
                msg_rows = conn.execute(
                    "SELECT cited_pages_json, sections_json FROM chat_messages WHERE chat_id = ?",
                    (chat_id,),
                ).fetchall()
                draft_rows = conn.execute(
                    "SELECT draft_json FROM ticket_drafts WHERE chat_id = ?",
                    (chat_id,),
                ).fetchall()

            for row in msg_rows:
                if row["cited_pages_json"]:
                    for pair in json.loads(row["cited_pages_json"]):
                        if (str(pair[0]), int(pair[1])) == target:
                            return True
                if row["sections_json"]:
                    sections = StructuredDiagnosticSections.model_validate_json(row["sections_json"])
                    for ref in _extract_references_from_sections(sections):
                        if (ref.document_id, ref.pdf_page) == target:
                            return True

            for row in draft_rows:
                draft = TicketDraft.model_validate_json(row["draft_json"])
                for ref in _extract_references_from_draft(draft):
                    if (ref.document_id, ref.pdf_page) == target:
                        return True
        return False

    def save_draft(self, draft: TicketDraft) -> TicketDraft:
        """Persist a verified TicketDraft losslessly in ticket_drafts.draft_json."""
        if not draft.verify_version_hash():
            raise DraftVersionConflictError(
                f"TicketDraft {draft.draft_id!r} version_hash does not match canonical draft content"
            )
        now = _utc_now_iso()
        draft_json = draft.model_dump_json()

        with self._write_tx() as conn:
            session_row = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (draft.chat_id,),
            ).fetchone()
            if session_row is None:
                raise SessionNotFoundError(f"Chat session not found: {draft.chat_id!r}")

            session_state = SessionState(str(session_row["state"]))
            if session_state in {SessionState.CANCELLED, SessionState.CLOSED}:
                raise InvalidStateTransitionError(
                    f"Cannot save draft into {session_state.value} session {draft.chat_id!r}"
                )

            current_cv = int(session_row["context_version"])
            if draft.context_version != current_cv:
                raise ContextVersionConflictError(
                    f"Cannot save draft for stale context_version {draft.context_version} "
                    f"(current {current_cv})"
                )

            if session_row["vehicle_id"] is not None and session_row["vehicle_id"] != draft.vehicle_id:
                raise StaleDraftError(
                    f"Draft vehicle_id {draft.vehicle_id!r} does not match session vehicle "
                    f"{session_row['vehicle_id']!r}"
                )
            if session_row["session_id"] is not None and session_row["session_id"] != draft.session_id:
                raise StaleDraftError(
                    f"Draft session_id {draft.session_id!r} does not match session "
                    f"{session_row['session_id']!r}"
                )
            if session_row["diagnosis_json"] is not None:
                pinned_ml = MLDiagnosis.model_validate_json(session_row["diagnosis_json"])
                if not hmac.compare_digest(draft.ml_fact_hash, pinned_ml.canonical_fact_hash()):
                    raise StaleDraftError(
                        "Draft ml_fact_hash does not match the pinned session ML diagnosis"
                    )

            existing = conn.execute(
                "SELECT chat_id, draft_version FROM ticket_drafts WHERE draft_id = ?",
                (draft.draft_id,),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO ticket_drafts (
                        draft_id, chat_id, vehicle_id, session_id, context_version,
                        anomaly_type, draft_version, version_hash, urgency,
                        can_submit, requires_ack, inspection_acknowledged,
                        human_edited, draft_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        draft.draft_id,
                        draft.chat_id,
                        draft.vehicle_id,
                        draft.session_id,
                        draft.context_version,
                        draft.anomaly_type,
                        draft.draft_version,
                        draft.version_hash,
                        draft.urgency,
                        int(draft.can_submit),
                        int(draft.requires_ack),
                        int(draft.inspection_acknowledged),
                        int(draft.human_edited),
                        draft_json,
                        now,
                        now,
                    ),
                )
            else:
                if str(existing["chat_id"]) != draft.chat_id:
                    raise DraftVersionConflictError(
                        f"Draft {draft.draft_id!r} belongs to another chat session"
                    )
                conn.execute(
                    """
                    UPDATE ticket_drafts
                    SET context_version = ?,
                        anomaly_type = ?,
                        draft_version = ?,
                        version_hash = ?,
                        urgency = ?,
                        can_submit = ?,
                        requires_ack = ?,
                        inspection_acknowledged = ?,
                        human_edited = ?,
                        draft_json = ?,
                        updated_at = ?
                    WHERE draft_id = ? AND chat_id = ?
                    """,
                    (
                        draft.context_version,
                        draft.anomaly_type,
                        draft.draft_version,
                        draft.version_hash,
                        draft.urgency,
                        int(draft.can_submit),
                        int(draft.requires_ack),
                        int(draft.inspection_acknowledged),
                        int(draft.human_edited),
                        draft_json,
                        now,
                        draft.draft_id,
                        draft.chat_id,
                    ),
                )

            conn.execute(
                "UPDATE chat_sessions SET active_draft_id = ?, updated_at = ? WHERE chat_id = ?",
                (draft.draft_id, now, draft.chat_id),
            )
            saved_row = conn.execute(
                "SELECT * FROM ticket_drafts WHERE chat_id = ? AND draft_id = ?",
                (draft.chat_id, draft.draft_id),
            ).fetchone()
        assert saved_row is not None
        return self._row_to_draft(saved_row)

    def load_draft(self, chat_id: str, draft_id: str) -> TicketDraft | None:
        """Load and integrity-verify a persisted TicketDraft from draft_json."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM ticket_drafts WHERE chat_id = ? AND draft_id = ?",
                (chat_id, draft_id),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_draft(row)

    def verify_draft_for_boundary(
        self,
        chat_id: str,
        draft_id: str,
        *,
        expected_context_version: int | None = None,
        expected_ml: MLDiagnosis | None = None,
        expected_index_version: str | None = None,
    ) -> TicketDraft:
        """Fail-closed freshness check verifying persisted proofs, context, ML hash, and index version."""
        with self._read_conn() as conn:
            session_row = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if session_row is None:
                raise SessionNotFoundError(f"Chat session not found: {chat_id!r}")
            draft_row = conn.execute(
                "SELECT * FROM ticket_drafts WHERE chat_id = ? AND draft_id = ?",
                (chat_id, draft_id),
            ).fetchone()
            if draft_row is None:
                raise DraftNotFoundError(f"Draft {draft_id!r} not found in chat {chat_id!r}")

        draft = self._row_to_draft(draft_row)
        session_state = SessionState(str(session_row["state"]))
        if session_state in {SessionState.CANCELLED, SessionState.CLOSED}:
            raise StaleDraftError(
                f"Draft {draft_id!r} cannot be used while session is {session_state.value}"
            )

        current_cv = int(session_row["context_version"])
        if draft.context_version != current_cv:
            raise ContextVersionConflictError(
                f"Draft {draft_id!r} belongs to stale context_version {draft.context_version} "
                f"(current {current_cv})"
            )
        if expected_context_version is not None and current_cv != expected_context_version:
            raise ContextVersionConflictError(
                f"Session context_version mismatch: expected {expected_context_version}, current {current_cv}"
            )
        active_draft_id = session_row["active_draft_id"]
        if isinstance(active_draft_id, str) and active_draft_id.strip() and active_draft_id != draft_id:
            raise StaleDraftError(
                f"Draft {draft_id!r} has been superseded by active draft {active_draft_id!r}"
            )

        pinned_ml = expected_ml
        if pinned_ml is None and session_row["diagnosis_json"] is not None:
            pinned_ml = MLDiagnosis.model_validate_json(session_row["diagnosis_json"])
        if pinned_ml is not None:
            if (
                draft.vehicle_id != pinned_ml.vehicle_id
                or draft.session_id != pinned_ml.session_id
                or not hmac.compare_digest(draft.ml_fact_hash, pinned_ml.canonical_fact_hash())
            ):
                raise StaleDraftError(
                    f"Draft {draft_id!r} ml_fact_hash/identity does not match current ML diagnosis"
                )

        if expected_index_version is not None:
            for ref in _extract_references_from_draft(draft):
                if ref.index_version != expected_index_version:
                    raise StaleDraftError(
                        f"Draft {draft_id!r} references stale index_version {ref.index_version!r} "
                        f"(expected {expected_index_version!r})"
                    )

        return draft

    def patch_draft(
        self,
        chat_id: str,
        draft_id: str,
        expected_version: int,
        expected_version_hash: str,
        patched: TicketDraft,
    ) -> TicketDraft:
        """Apply a CAS-guarded draft update, advancing version and resetting ACK on content edits."""
        if patched.chat_id != chat_id or patched.draft_id != draft_id:
            raise DraftVersionConflictError(
                f"Patched draft identity ({patched.chat_id!r}, {patched.draft_id!r}) "
                f"does not match ({chat_id!r}, {draft_id!r})"
            )
        now = _utc_now_iso()

        with self._write_tx() as conn:
            session_row = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if session_row is None:
                raise SessionNotFoundError(f"Chat session not found: {chat_id!r}")

            session_state = SessionState(str(session_row["state"]))
            if session_state in {SessionState.SUBMITTING, SessionState.CANCELLED, SessionState.CLOSED}:
                raise InvalidStateTransitionError(
                    f"Cannot patch draft while session {chat_id!r} is in state {session_state.value}"
                )

            draft_row = conn.execute(
                "SELECT * FROM ticket_drafts WHERE chat_id = ? AND draft_id = ?",
                (chat_id, draft_id),
            ).fetchone()
            if draft_row is None:
                raise DraftNotFoundError(f"Draft {draft_id!r} not found in chat {chat_id!r}")

            existing = self._row_to_draft(draft_row)
            current_cv = int(session_row["context_version"])
            if existing.context_version != current_cv or patched.context_version != current_cv:
                raise ContextVersionConflictError(
                    f"Cannot patch draft {draft_id!r}: context_version does not match active {current_cv}"
                )
            active_draft_id = session_row["active_draft_id"]
            if isinstance(active_draft_id, str) and active_draft_id.strip() and active_draft_id != draft_id:
                raise StaleDraftError(
                    f"Cannot patch superseded draft {draft_id!r} (active draft is {active_draft_id!r})"
                )

            if (
                existing.draft_version != expected_version
                or not hmac.compare_digest(existing.version_hash, expected_version_hash)
            ):
                raise DraftVersionConflictError(
                    f"Draft CAS mismatch for {draft_id!r}: expected v{expected_version}/{expected_version_hash[:12]}, "
                    f"found v{existing.draft_version}/{existing.version_hash[:12]}"
                )

            if patched.vehicle_id != existing.vehicle_id or patched.session_id != existing.session_id:
                raise StaleDraftError("Patched draft cannot change bound vehicle_id or session_id")
            if not hmac.compare_digest(patched.ml_fact_hash, existing.ml_fact_hash):
                raise StaleDraftError("Patched draft cannot alter pinned ml_fact_hash")
            if session_row["diagnosis_json"] is not None:
                pinned_ml = MLDiagnosis.model_validate_json(session_row["diagnosis_json"])
                if not hmac.compare_digest(patched.ml_fact_hash, pinned_ml.canonical_fact_hash()):
                    raise StaleDraftError("Patched draft ml_fact_hash is stale for pinned diagnosis")

            if patched.draft_version < expected_version or patched.draft_version > expected_version + 1:
                raise DraftVersionConflictError(
                    f"Invalid patched draft_version {patched.draft_version} for expected v{expected_version}"
                )

            content_changed = any(
                getattr(existing, field_name) != getattr(patched, field_name)
                for field_name in _DRAFT_CONTENT_FIELDS
            )
            if content_changed:
                next_ack = False
                next_human_edited = True
            else:
                next_ack = patched.inspection_acknowledged
                next_human_edited = existing.human_edited or patched.human_edited

            candidate_payload = patched.model_dump(mode="python")
            candidate_payload["draft_version"] = expected_version + 1
            candidate_payload["inspection_acknowledged"] = next_ack
            candidate_payload["human_edited"] = next_human_edited
            next_draft = TicketDraft.model_validate(candidate_payload).with_computed_version_hash()

            cursor = conn.execute(
                """
                UPDATE ticket_drafts
                SET anomaly_type = ?,
                    draft_version = ?,
                    version_hash = ?,
                    urgency = ?,
                    can_submit = ?,
                    requires_ack = ?,
                    inspection_acknowledged = ?,
                    human_edited = ?,
                    draft_json = ?,
                    updated_at = ?
                WHERE chat_id = ? AND draft_id = ? AND draft_version = ? AND version_hash = ?
                """,
                (
                    next_draft.anomaly_type,
                    next_draft.draft_version,
                    next_draft.version_hash,
                    next_draft.urgency,
                    int(next_draft.can_submit),
                    int(next_draft.requires_ack),
                    int(next_draft.inspection_acknowledged),
                    int(next_draft.human_edited),
                    next_draft.model_dump_json(),
                    now,
                    chat_id,
                    draft_id,
                    expected_version,
                    expected_version_hash,
                ),
            )
            if cursor.rowcount != 1:
                raise DraftVersionConflictError(
                    f"Concurrent modification detected while patching draft {draft_id!r}"
                )
            updated_row = conn.execute(
                "SELECT * FROM ticket_drafts WHERE chat_id = ? AND draft_id = ?",
                (chat_id, draft_id),
            ).fetchone()
        assert updated_row is not None
        return self._row_to_draft(updated_row)

    def acquire_submission_lock(
        self,
        chat_id: str,
        draft: TicketDraft,
        idempotency_key: str,
        correlation_id: str,
    ) -> SubmissionRecord:
        """Acquire a fenced SUBMITTING lease guarded by SQLite session-level uniqueness."""
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise ValueError("idempotency_key must be a non-blank string")
        if not isinstance(correlation_id, str) or not correlation_id.strip():
            raise ValueError("correlation_id must be a non-blank string")

        clean_idem = idempotency_key.strip()
        clean_corr = correlation_id.strip()
        submission_id = f"sub-{uuid.uuid4().hex}"
        now = _utc_now_iso()

        with self._write_tx() as conn:
            session_row = conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if session_row is None:
                raise SessionNotFoundError(f"Chat session not found: {chat_id!r}")

            current_state = SessionState(str(session_row["state"]))
            current_cv = int(session_row["context_version"])
            if draft.chat_id != chat_id:
                raise DraftVersionConflictError("Draft chat_id does not match target chat_id")
            if draft.context_version != current_cv:
                raise ContextVersionConflictError(
                    f"Cannot submit draft from stale context_version {draft.context_version} "
                    f"(current {current_cv})"
                )
            active_draft_id = session_row["active_draft_id"]
            if isinstance(active_draft_id, str) and active_draft_id.strip() and active_draft_id != draft.draft_id:
                raise StaleDraftError(
                    f"Cannot submit superseded draft {draft.draft_id!r} (active draft is {active_draft_id!r})"
                )

            draft_row = conn.execute(
                "SELECT * FROM ticket_drafts WHERE chat_id = ? AND draft_id = ?",
                (chat_id, draft.draft_id),
            ).fetchone()
            if draft_row is None:
                raise DraftNotFoundError(f"Draft {draft.draft_id!r} not found in chat {chat_id!r}")

            stored_draft = self._row_to_draft(draft_row)
            if (
                stored_draft.draft_version != draft.draft_version
                or not hmac.compare_digest(stored_draft.version_hash, draft.version_hash)
            ):
                raise DraftVersionConflictError(
                    f"Submission CAS mismatch for draft {draft.draft_id!r}: "
                    f"expected v{stored_draft.draft_version}/{stored_draft.version_hash[:12]}"
                )

            if session_row["diagnosis_json"] is not None:
                pinned_ml = MLDiagnosis.model_validate_json(session_row["diagnosis_json"])
                if not hmac.compare_digest(stored_draft.ml_fact_hash, pinned_ml.canonical_fact_hash()):
                    raise StaleDraftError(
                        "Cannot submit draft whose ml_fact_hash does not match pinned diagnosis"
                    )

            if not stored_draft.can_submit or stored_draft.evidence_gap is not None:
                raise SubmissionConflictError(
                    "Draft is not eligible for TOiR submission",
                    code="DRAFT_NOT_SUBMITTABLE",
                )

            payload_dict = stored_draft.to_toir_payload()
            payload_json = json.dumps(
                payload_dict,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )

            gen_row = conn.execute(
                """
                SELECT COALESCE(MAX(lease_generation), 0) AS max_gen
                FROM ticket_submissions
                WHERE vehicle_id = ? AND session_id = ?
                """,
                (stored_draft.vehicle_id, stored_draft.session_id),
            ).fetchone()
            next_lease_generation = int(gen_row["max_gen"]) + 1 if gen_row is not None else 1

            try:
                conn.execute(
                    """
                    INSERT INTO ticket_submissions (
                        submission_id, chat_id, draft_id, draft_version, version_hash,
                        vehicle_id, session_id, idempotency_key, lease_generation,
                        status, external_ticket_id, http_status, error_code,
                        payload_json, correlation_id, recovered_on_startup,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, 0, ?, ?)
                    """,
                    (
                        submission_id,
                        chat_id,
                        stored_draft.draft_id,
                        stored_draft.draft_version,
                        stored_draft.version_hash,
                        stored_draft.vehicle_id,
                        stored_draft.session_id,
                        clean_idem,
                        next_lease_generation,
                        SubmissionStatus.SUBMITTING.value,
                        payload_json,
                        clean_corr,
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                blocking = conn.execute(
                    """
                    SELECT submission_id, status
                    FROM ticket_submissions
                    WHERE vehicle_id = ? AND session_id = ?
                      AND status IN ('SUBMITTING', 'SUBMITTED', 'SUBMIT_UNKNOWN')
                    ORDER BY lease_generation DESC
                    LIMIT 1
                    """,
                    (stored_draft.vehicle_id, stored_draft.session_id),
                ).fetchone()
                if blocking is not None:
                    existing_status = SubmissionStatus(str(blocking["status"]))
                    code_map = {
                        SubmissionStatus.SUBMITTED: "DUPLICATE_SUBMISSION",
                        SubmissionStatus.SUBMIT_UNKNOWN: "SUBMISSION_OUTCOME_UNKNOWN",
                        SubmissionStatus.SUBMITTING: "SUBMISSION_IN_PROGRESS",
                    }
                    raise SubmissionConflictError(
                        f"Submission blocked for ({stored_draft.vehicle_id}, {stored_draft.session_id}): "
                        f"existing row {blocking['submission_id']} has status {existing_status.value}",
                        code=code_map[existing_status],
                        existing_status=existing_status,
                        existing_submission_id=str(blocking["submission_id"]),
                    ) from exc

                idem_row = conn.execute(
                    """
                    SELECT submission_id, status
                    FROM ticket_submissions
                    WHERE idempotency_key = ?
                      AND status IN ('SUBMITTING', 'SUBMITTED', 'SUBMIT_UNKNOWN')
                    ORDER BY lease_generation DESC
                    LIMIT 1
                    """,
                    (clean_idem,),
                ).fetchone()
                if idem_row is None:
                    idem_row = conn.execute(
                        "SELECT submission_id, status FROM ticket_submissions WHERE idempotency_key = ?",
                        (clean_idem,),
                    ).fetchone()
                duplicate_status = (
                    SubmissionStatus(str(idem_row["status"])) if idem_row is not None else None
                )
                existing_id = str(idem_row["submission_id"]) if idem_row is not None else None
                raise SubmissionConflictError(
                    f"Duplicate idempotency_key {clean_idem!r}",
                    code="DUPLICATE_IDEMPOTENCY_KEY",
                    existing_status=duplicate_status,
                    existing_submission_id=existing_id,
                ) from exc

            if not is_transition_allowed(current_state, SessionState.SUBMITTING):
                raise InvalidStateTransitionError(
                    f"Cannot transition chat {chat_id!r} from {current_state.value} to SUBMITTING"
                )

            conn.execute(
                """
                UPDATE chat_sessions
                SET state = ?, active_draft_id = ?, updated_at = ?
                WHERE chat_id = ? AND context_version = ?
                """,
                (
                    SessionState.SUBMITTING.value,
                    stored_draft.draft_id,
                    now,
                    chat_id,
                    current_cv,
                ),
            )
            inserted = conn.execute(
                "SELECT * FROM ticket_submissions WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()

        assert inserted is not None
        return self._row_to_submission(inserted)

    def finalize_submission(
        self,
        submission_id: str,
        lease_generation: int,
        status: SubmissionStatus,
        *,
        external_ticket_id: str | None = None,
        http_status: int | None = None,
        error_code: str | None = None,
    ) -> SubmissionRecord:
        """Finalize an active SUBMITTING lease with strict lease_generation fencing."""
        if status not in _SUBMISSION_TO_SESSION_STATE:
            raise ValueError(
                f"finalize_submission requires terminal/failed status, got {status.value!r}"
            )
        if status == SubmissionStatus.SUBMITTED:
            if not isinstance(external_ticket_id, str) or not external_ticket_id.strip():
                raise ValueError("external_ticket_id is required when finalizing as SUBMITTED")
            clean_ticket_id: str | None = external_ticket_id.strip()
        else:
            clean_ticket_id = (
                external_ticket_id.strip()
                if isinstance(external_ticket_id, str) and external_ticket_id.strip()
                else None
            )

        now = _utc_now_iso()
        target_session_state = _SUBMISSION_TO_SESSION_STATE[status]

        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM ticket_submissions WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            if row is None:
                raise StateStoreError(f"Submission not found: {submission_id!r}")

            current_status = SubmissionStatus(str(row["status"]))
            current_lease = int(row["lease_generation"])
            if current_status != SubmissionStatus.SUBMITTING:
                raise LeaseFencingError(
                    f"Submission {submission_id!r} is already in status {current_status.value}"
                )
            if current_lease != lease_generation:
                raise LeaseFencingError(
                    f"Stale lease_generation {lease_generation} for submission {submission_id!r} "
                    f"(active lease is {current_lease})"
                )

            cursor = conn.execute(
                """
                UPDATE ticket_submissions
                SET status = ?,
                    external_ticket_id = ?,
                    http_status = ?,
                    error_code = ?,
                    updated_at = ?
                WHERE submission_id = ? AND lease_generation = ? AND status = 'SUBMITTING'
                """,
                (
                    status.value,
                    clean_ticket_id,
                    http_status,
                    error_code,
                    now,
                    submission_id,
                    lease_generation,
                ),
            )
            if cursor.rowcount != 1:
                raise LeaseFencingError(
                    f"Failed to finalize submission {submission_id!r} under lease {lease_generation}"
                )

            conn.execute(
                """
                UPDATE chat_sessions
                SET state = ?, updated_at = ?
                WHERE chat_id = ? AND state = 'SUBMITTING'
                """,
                (target_session_state.value, now, str(row["chat_id"])),
            )
            self._sync_active_vehicle_context(conn, chat_id=str(row["chat_id"]), now=now)

            updated = conn.execute(
                "SELECT * FROM ticket_submissions WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()

        assert updated is not None
        return self._row_to_submission(updated)

    def recover_orphaned_submissions(self) -> int:
        """Convert orphaned SUBMITTING rows, sessions, and vehicle contexts to SUBMIT_UNKNOWN on startup."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            cursor = conn.execute(
                """
                UPDATE ticket_submissions
                SET status = 'SUBMIT_UNKNOWN',
                    error_code = 'PROCESS_CRASH_DURING_SUBMIT',
                    recovered_on_startup = 1,
                    updated_at = ?
                WHERE status = 'SUBMITTING'
                """,
                (now,),
            )
            recovered_count = int(cursor.rowcount)
            conn.execute(
                """
                UPDATE chat_sessions
                SET state = 'SUBMIT_UNKNOWN',
                    updated_at = ?
                WHERE state = 'SUBMITTING'
                """,
                (now,),
            )
            conn.execute(
                """
                UPDATE vehicle_contexts
                SET state = 'SUBMIT_UNKNOWN',
                    updated_at = ?
                WHERE state = 'SUBMITTING'
                """,
                (now,),
            )
        return recovered_count

    def list_unknown_submissions(self, *, limit: int = 100) -> list[SubmissionRecord]:
        """Return submissions currently stuck in SUBMIT_UNKNOWN for operator reconciliation."""
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit!r}")
        with self._write_tx() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM ticket_submissions
                WHERE status = 'SUBMIT_UNKNOWN'
                ORDER BY updated_at ASC, submission_id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_submission(row) for row in rows]

    def reconcile_unknown_submission(
        self,
        submission_id: str,
        *,
        resolved_status: str,
        external_ticket_id: str | None = None,
        error_code: str | None = None,
    ) -> SubmissionRecord:
        """Atomically reconcile a SUBMIT_UNKNOWN submission to SUBMITTED or SUBMIT_FAILED."""
        if resolved_status not in {"SUBMITTED", "SUBMIT_FAILED"}:
            raise ValueError(
                f"Unsupported resolved_status: {resolved_status!r}. "
                "Expected 'SUBMITTED' or 'SUBMIT_FAILED'."
            )
        now = _utc_now_iso()
        with self._write_tx() as conn:
            existing = conn.execute(
                """
                SELECT *
                FROM ticket_submissions
                WHERE submission_id = ?
                """,
                (submission_id,),
            ).fetchone()
            if existing is None:
                raise ValueError(f"Submission not found: {submission_id!r}")
            current_status = str(existing["status"])
            if current_status != "SUBMIT_UNKNOWN":
                raise ValueError(
                    f"Submission {submission_id!r} is in status {current_status!r}, "
                    "expected 'SUBMIT_UNKNOWN'."
                )
            cursor = conn.execute(
                """
                UPDATE ticket_submissions
                SET status = ?,
                    external_ticket_id = COALESCE(?, external_ticket_id),
                    error_code = ?,
                    updated_at = ?
                WHERE submission_id = ? AND status = 'SUBMIT_UNKNOWN'
                """,
                (
                    resolved_status,
                    external_ticket_id,
                    error_code,
                    now,
                    submission_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    f"Submission {submission_id!r} could not be reconciled from 'SUBMIT_UNKNOWN'."
                )
            chat_id = existing["chat_id"]
            if chat_id is not None:
                conn.execute(
                    """
                    UPDATE chat_sessions
                    SET state = ?,
                        updated_at = ?
                    WHERE chat_id = ? AND state = 'SUBMIT_UNKNOWN'
                    """,
                    (resolved_status, now, chat_id),
                )
                conn.execute(
                    """
                    UPDATE vehicle_contexts
                    SET state = ?,
                        updated_at = ?
                    WHERE chat_id = ? AND vehicle_id = ? AND session_id = ? AND state = 'SUBMIT_UNKNOWN'
                    """,
                    (resolved_status, now, chat_id, existing["vehicle_id"], existing["session_id"]),
                )
            updated = conn.execute(
                """
                SELECT *
                FROM ticket_submissions
                WHERE submission_id = ?
                """,
                (submission_id,),
            ).fetchone()
        if updated is None:
            raise ValueError(f"Submission disappeared after update: {submission_id!r}")
        return self._row_to_submission(updated)

    def list_submitted_tickets_for_vehicle(self, vehicle_id: str) -> list[SubmissionRecord]:
        """List all SUBMITTED ticket submissions for a vehicle ordered chronologically."""
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM ticket_submissions
                WHERE vehicle_id = ? AND status = 'SUBMITTED'
                ORDER BY created_at ASC, submission_id ASC
                """,
                (vehicle_id,),
            ).fetchall()
        return [self._row_to_submission(row) for row in rows]

    def list_submitted_tickets_for_vehicle_enriched(
        self,
        vehicle_id: str,
        *,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """List SUBMITTED tickets for vehicle_id enriched with anomaly_type, urgency, and conclusion."""
        bounded = max(1, min(int(limit), 50))
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM ticket_submissions
                WHERE vehicle_id = ? AND status = 'SUBMITTED'
                ORDER BY created_at ASC, submission_id ASC
                """,
                (vehicle_id,),
            ).fetchall()
        enriched: list[dict[str, Any]] = []
        for row in rows[-bounded:]:
            anomaly_type: str | None = None
            urgency: str | None = None
            conclusion: str | None = None
            try:
                payload = json.loads(row["payload_json"])
                if isinstance(payload, dict):
                    raw_at = payload.get("anomaly_type")
                    if isinstance(raw_at, str) and raw_at.strip():
                        anomaly_type = raw_at.strip()
                    raw_urg = payload.get("urgency")
                    if isinstance(raw_urg, str) and raw_urg.strip():
                        urgency = raw_urg.strip()
                    raw_concl = payload.get("conclusion")
                    if isinstance(raw_concl, str) and raw_concl.strip():
                        conclusion = raw_concl.strip()[:280]
            except (ValueError, TypeError):
                pass
            enriched.append(
                {
                    "submission_id": str(row["submission_id"]),
                    "external_ticket_id": row["external_ticket_id"],
                    "session_id": str(row["session_id"]),
                    "draft_id": str(row["draft_id"]),
                    "status": str(row["status"]),
                    "anomaly_type": anomaly_type,
                    "urgency": urgency,
                    "conclusion": conclusion,
                    "created_at": str(row["created_at"]),
                }
            )
        return enriched

    def list_submissions_for_chat(self, chat_id: str) -> list[SubmissionRecord]:
        """List all submission attempts recorded for a chat ordered chronologically."""
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM ticket_submissions
                WHERE chat_id = ?
                ORDER BY created_at ASC, lease_generation ASC, submission_id ASC
                """,
                (chat_id,),
            ).fetchall()
        return [self._row_to_submission(row) for row in rows]

    def list_submissions_for_vehicle_session(
        self,
        *,
        vehicle_id: str,
        session_id: str,
        chat_id: str | None = None,
        owner_id: str | None = None,
    ) -> list[SubmissionRecord]:
        """List submissions strictly scoped to (vehicle_id, session_id) within the caller's scope."""
        with self._read_conn() as conn:
            if owner_id is not None:
                rows = conn.execute(
                    """
                    SELECT ts.* FROM ticket_submissions ts
                    JOIN chat_sessions cs ON cs.chat_id = ts.chat_id
                    WHERE cs.owner_id = ? AND ts.vehicle_id = ? AND ts.session_id = ?
                    ORDER BY ts.created_at ASC, ts.lease_generation ASC, ts.submission_id ASC
                    """,
                    (owner_id, vehicle_id, session_id),
                ).fetchall()
            elif chat_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM ticket_submissions
                    WHERE chat_id = ? AND vehicle_id = ? AND session_id = ?
                    ORDER BY created_at ASC, lease_generation ASC, submission_id ASC
                    """,
                    (chat_id, vehicle_id, session_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM ticket_submissions
                    WHERE vehicle_id = ? AND session_id = ?
                    ORDER BY created_at ASC, lease_generation ASC, submission_id ASC
                    """,
                    (vehicle_id, session_id),
                ).fetchall()
        return [self._row_to_submission(row) for row in rows]

    def list_vehicle_contexts(
        self,
        *,
        chat_id: str | None = None,
        owner_id: str | None = None,
        vehicle_id: str | None = None,
    ) -> list[VehicleSessionContext]:
        """List persisted vehicle/session conversation contexts within the caller's authorization scope."""
        with self._read_conn() as conn:
            resolved_owner = owner_id
            if resolved_owner is None and chat_id is not None:
                c_row = conn.execute(
                    "SELECT owner_id FROM chat_sessions WHERE chat_id = ?",
                    (chat_id,),
                ).fetchone()
                if c_row is not None and c_row["owner_id"] is not None:
                    resolved_owner = str(c_row["owner_id"])

            if resolved_owner is not None:
                scope_key = _scope_key_for(resolved_owner, chat_id or "")
            elif chat_id is not None:
                scope_key = _scope_key_for(None, chat_id)
            else:
                return []

            if vehicle_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM vehicle_contexts
                    WHERE scope_key = ? AND vehicle_id = ?
                    ORDER BY last_active_at DESC, conversation_id ASC
                    """,
                    (scope_key, vehicle_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM vehicle_contexts
                    WHERE scope_key = ?
                    ORDER BY last_active_at DESC, conversation_id ASC
                    """,
                    (scope_key,),
                ).fetchall()
            return [self._row_to_vehicle_context(conn, row) for row in rows]

    def list_messages_for_vehicle(
        self,
        *,
        vehicle_id: str,
        chat_id: str | None = None,
        owner_id: str | None = None,
        exclude_conversation_id: str | None = None,
        limit: int = 30,
    ) -> list[ChatMessage]:
        """Return messages strictly bound to vehicle_id within the caller's authorized scope."""
        bounded = max(1, min(int(limit), 200))
        with self._read_conn() as conn:
            resolved_owner = owner_id
            if resolved_owner is None and chat_id is not None:
                c_row = conn.execute(
                    "SELECT owner_id FROM chat_sessions WHERE chat_id = ?",
                    (chat_id,),
                ).fetchone()
                if c_row is not None and c_row["owner_id"] is not None:
                    resolved_owner = str(c_row["owner_id"])

            params: list[Any]
            if resolved_owner is not None:
                scope_key = _scope_key_for(resolved_owner, chat_id or "")
                sql = """
                    SELECT cm.* FROM chat_messages cm
                    JOIN vehicle_contexts vc ON vc.conversation_id = cm.conversation_id
                    WHERE vc.scope_key = ? AND cm.vehicle_id = ?
                """
                params = [scope_key, vehicle_id]
            elif chat_id is not None:
                sql = """
                    SELECT cm.* FROM chat_messages cm
                    WHERE cm.chat_id = ? AND cm.vehicle_id = ?
                """
                params = [chat_id, vehicle_id]
            else:
                return []

            if exclude_conversation_id is not None:
                sql += " AND (cm.conversation_id IS NULL OR cm.conversation_id != ?)"
                params.append(exclude_conversation_id)
            sql += " ORDER BY cm.message_id DESC LIMIT ?"
            params.append(bounded)
            rows = conn.execute(sql, tuple(params)).fetchall()
        rows.reverse()
        return [self._row_to_chat_message(row) for row in rows]

    def list_diagnosed_sessions_for_vehicle(
        self,
        vehicle_id: str,
        *,
        chat_id: str | None = None,
        owner_id: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Return persisted ML diagnoses captured in vehicle_contexts for vehicle_id (scoped if provided)."""
        bounded = max(1, min(int(limit), 50))
        with self._read_conn() as conn:
            resolved_owner = owner_id
            if resolved_owner is None and chat_id is not None:
                c_row = conn.execute(
                    "SELECT owner_id FROM chat_sessions WHERE chat_id = ?",
                    (chat_id,),
                ).fetchone()
                if c_row is not None and c_row["owner_id"] is not None:
                    resolved_owner = str(c_row["owner_id"])

            if resolved_owner is not None:
                rows = conn.execute(
                    """
                    SELECT session_id, diagnosis_json, updated_at
                    FROM vehicle_contexts
                    WHERE scope_key = ? AND vehicle_id = ? AND diagnosis_json IS NOT NULL
                    ORDER BY updated_at ASC, session_id ASC
                    """,
                    (_scope_key_for(resolved_owner, chat_id or ""), vehicle_id),
                ).fetchall()
            elif chat_id is not None:
                rows = conn.execute(
                    """
                    SELECT session_id, diagnosis_json, updated_at
                    FROM vehicle_contexts
                    WHERE scope_key = ? AND vehicle_id = ? AND diagnosis_json IS NOT NULL
                    ORDER BY updated_at ASC, session_id ASC
                    """,
                    (_scope_key_for(None, chat_id), vehicle_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT session_id, diagnosis_json, updated_at
                    FROM vehicle_contexts
                    WHERE vehicle_id = ? AND diagnosis_json IS NOT NULL
                    ORDER BY updated_at ASC, session_id ASC
                    """,
                    (vehicle_id,),
                ).fetchall()

        out: list[dict[str, Any]] = []
        seen_sessions: set[str] = set()
        for row in reversed(rows):
            sid = str(row["session_id"])
            if sid in seen_sessions:
                continue
            try:
                diag = MLDiagnosis.model_validate_json(row["diagnosis_json"])
            except ValidationError:
                continue
            seen_sessions.add(sid)
            out.append(
                {
                    "session_id": diag.session_id,
                    "recorded_at": str(row["updated_at"]),
                    "status": diag.status,
                    "signal_quality": diag.signal_quality,
                    "anomaly_score": diag.anomaly_score,
                    "confidence": diag.confidence,
                    "anomaly_type": diag.anomaly_type,
                    "anomaly_title": diag.anomaly_title,
                }
            )
            if len(out) >= bounded:
                break
        out.reverse()
        return out

    def record_attempt(self, record: AttemptRecord) -> None:
        """Persist a pipeline step AttemptRecord, preserving NULL for unknown tokens/costs."""
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO llm_attempts (
                    attempt_id, chat_id, scenario_id, correlation_id,
                    step_kind, provider, model,
                    prompt_tokens, completion_tokens, embedding_tokens,
                    llm_cost_usd, embedding_cost_usd,
                    usage_source, accounting_complete,
                    latency_ms, succeeded, error_code, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.attempt_id,
                    record.chat_id,
                    record.scenario_id,
                    record.correlation_id,
                    record.step_kind,
                    record.provider,
                    record.model,
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.embedding_tokens,
                    record.llm_cost_usd,
                    record.embedding_cost_usd,
                    record.usage_source,
                    int(record.accounting_complete),
                    record.latency_ms,
                    int(record.succeeded),
                    record.error_code,
                    record.created_at,
                ),
            )

    def list_attempts(self, scenario_id: str | None = None) -> list[AttemptRecord]:
        """List persisted attempt records, optionally filtered by scenario_id."""
        with self._read_conn() as conn:
            if scenario_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM llm_attempts
                    WHERE scenario_id = ?
                    ORDER BY created_at ASC, attempt_id ASC
                    """,
                    (scenario_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM llm_attempts ORDER BY created_at ASC, attempt_id ASC"
                ).fetchall()
        return [self._row_to_attempt(row) for row in rows]

    def record_support_event(self, event: Mapping[str, Any]) -> None:
        """Persist a strictly metadata-only structured support escalation event."""
        event_id = str(event.get("event_id") or f"esc-{uuid.uuid4().hex[:12]}")
        timestamp = str(event.get("timestamp") or _utc_now_iso())
        correlation_id = str(event.get("correlation_id") or "corr-unknown")
        escalation_kind = str(event.get("escalation_kind") or "unresolved_question")
        route = str(event.get("route") or "")
        raw_cv = event.get("context_version")
        context_version = int(raw_cv) if isinstance(raw_cv, int) else None
        payload_json = json.dumps(dict(event), ensure_ascii=False, separators=(",", ":"))
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO support_events (
                    event_id, timestamp, correlation_id, escalation_kind, route,
                    chat_id, context_version, vehicle_id, session_id,
                    engine_model, engine_group, session_state, anomaly_type,
                    event_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    timestamp,
                    correlation_id,
                    escalation_kind,
                    route,
                    str(event["chat_id"]) if event.get("chat_id") is not None else None,
                    context_version,
                    str(event["vehicle_id"]) if event.get("vehicle_id") is not None else None,
                    str(event["session_id"]) if event.get("session_id") is not None else None,
                    str(event["engine_model"]) if event.get("engine_model") is not None else None,
                    str(event["engine_group"]) if event.get("engine_group") is not None else None,
                    str(event["session_state"]) if event.get("session_state") is not None else None,
                    str(event["anomaly_type"]) if event.get("anomaly_type") is not None else None,
                    payload_json,
                ),
            )

    def list_support_events(self, *, limit: int = 256) -> list[dict[str, Any]]:
        """List persisted metadata-only support escalation events ordered chronologically."""
        bounded = max(1, min(int(limit), 1000))
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT event_json FROM support_events
                ORDER BY timestamp DESC, event_id DESC
                LIMIT ?
                """,
                (bounded,),
            ).fetchall()
        events: list[dict[str, Any]] = []
        for row in reversed(rows):
            try:
                parsed = json.loads(str(row["event_json"]))
                if isinstance(parsed, dict):
                    events.append(parsed)
            except (ValueError, TypeError):
                continue
        return events

    def health_check(self) -> bool:
        """Probe SQLite connection pool liveness via lightweight SELECT 1."""
        try:
            with self._read_conn() as conn:
                row = conn.execute("SELECT 1").fetchone()
            return row is not None and int(row[0]) == 1
        except Exception:
            return False

    def close_all(self) -> None:
        """Close all pooled SQLite connections so database files can be unlinked cleanly."""
        self._pool.close_all()
