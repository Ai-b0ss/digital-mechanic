from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.state_store import (
    _MIGRATION_COLUMNS,
    SQLiteStateStore,
    _migrate_legacy_columns,
    _SQLiteConnectionPool,
)


def test_schema_migrations_records_v1_base_and_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    store = SQLiteStateStore(db_path)
    try:
        with sqlite3.connect(str(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT version, applied_at FROM schema_migrations ORDER BY version"
            ).fetchall()
            versions = {str(r["version"]): str(r["applied_at"]) for r in rows}
        assert "v1_base" in versions
        assert versions["v1_base"]

        with sqlite3.connect(str(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            _migrate_legacy_columns(conn)
            row = conn.execute(
                "SELECT applied_at FROM schema_migrations WHERE version = 'v1_base'"
            ).fetchone()
        assert row is not None
        assert str(row["applied_at"]) == versions["v1_base"]
    finally:
        store.close_all()


def test_migrate_legacy_columns_records_added_columns(tmp_path: Path) -> None:
    if not _MIGRATION_COLUMNS:
        pytest.skip("No legacy migration columns configured")
    table, column, _col_def = _MIGRATION_COLUMNS[0]
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        for tbl in sorted({t for t, _, _ in _MIGRATION_COLUMNS}):
            conn.execute(f"CREATE TABLE {tbl} (id INTEGER PRIMARY KEY)")
        _migrate_legacy_columns(conn)
        versions = {
            str(r["version"])
            for r in conn.execute("SELECT version FROM schema_migrations").fetchall()
        }
    assert "v1_base" in versions
    assert f"col:{table}.{column}" in versions


@pytest.mark.parametrize(
    ("mode", "expected_pragma"),
    [
        ("NORMAL", 1),
        ("normal", 1),
        ("FULL", 2),
        ("full", 2),
    ],
)
def test_connection_pool_applies_valid_synchronous_mode(
    tmp_path: Path,
    mode: str,
    expected_pragma: int,
) -> None:
    pool = _SQLiteConnectionPool(tmp_path / "pool.db", synchronous_mode=mode)
    conn = pool._open_connection(enable_wal=True)
    try:
        actual = conn.execute("PRAGMA synchronous").fetchone()
        assert actual is not None
        assert int(actual[0]) == expected_pragma
    finally:
        conn.close()


@pytest.mark.parametrize("bad_mode", ["OFF", "EXTRA", "NORMAL; DROP TABLE x"])
def test_connection_pool_rejects_invalid_synchronous_mode(
    tmp_path: Path,
    bad_mode: str,
) -> None:
    with pytest.raises(ValueError, match="Unsupported synchronous_mode"):
        _SQLiteConnectionPool(tmp_path / "bad.db", synchronous_mode=bad_mode)


def test_list_unknown_submissions_validates_limit(tmp_path: Path) -> None:
    store = SQLiteStateStore(tmp_path / "limit.db")
    try:
        with pytest.raises(ValueError, match="limit must be positive"):
            store.list_unknown_submissions(limit=0)
        with pytest.raises(ValueError, match="limit must be positive"):
            store.list_unknown_submissions(limit=-5)
    finally:
        store.close_all()


def test_recover_and_reconcile_unknown_submissions(tmp_path: Path) -> None:
    db_path = tmp_path / "recovery.db"
    store = SQLiteStateStore(db_path)
    try:
        now = "2026-12-22T00:00:00+00:00"
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute("PRAGMA foreign_keys = OFF")
            conn.execute(
                """
                INSERT INTO chat_sessions (
                    chat_id, token_hash, state, context_version, vehicle_id, session_id, created_at, updated_at
                )
                VALUES
                    ('chat-1', 'tok-1', 'SUBMITTING', 1, 'veh-1', 'sess-1', ?, ?),
                    ('chat-2', 'tok-2', 'SUBMITTING', 1, 'veh-2', 'sess-2', ?, ?)
                """,
                (now, now, now, now),
            )
            conn.execute(
                """
                INSERT INTO vehicle_contexts (
                    conversation_id, scope_key, chat_id, vehicle_id, session_id, state,
                    created_at, updated_at, last_active_at
                )
                VALUES
                    ('conv-1', 'scope-1', 'chat-1', 'veh-1', 'sess-1', 'SUBMITTING', ?, ?, ?),
                    ('conv-2', 'scope-2', 'chat-2', 'veh-2', 'sess-2', 'SUBMITTING', ?, ?, ?)
                """,
                (now, now, now, now, now, now),
            )
            conn.execute(
                """
                INSERT INTO ticket_submissions (
                    submission_id, chat_id, draft_id, draft_version, version_hash,
                    vehicle_id, session_id, idempotency_key, lease_generation, status,
                    error_code, payload_json, correlation_id, recovered_on_startup,
                    created_at, updated_at
                )
                VALUES
                    ('sub-1', 'chat-1', 'draft-1', 1, 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'veh-1', 'sess-1', 'idem-1', 1,
                     'SUBMITTING', NULL, '{}', 'corr-1', 0, ?, ?),
                    ('sub-2', 'chat-2', 'draft-2', 1, 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', 'veh-2', 'sess-2', 'idem-2', 1,
                     'SUBMITTING', NULL, '{}', 'corr-2', 0, ?, ?)
                """,
                (now, now, now, now),
            )

        assert store.recover_orphaned_submissions() == 2

        unknown = store.list_unknown_submissions(limit=10)
        assert [rec.submission_id for rec in unknown] == ["sub-1", "sub-2"]

        with pytest.raises(ValueError, match="Unsupported resolved_status"):
            store.reconcile_unknown_submission("sub-1", resolved_status="PENDING")

        with pytest.raises(ValueError, match="Submission not found"):
            store.reconcile_unknown_submission("missing", resolved_status="SUBMITTED")

        reconciled_ok = store.reconcile_unknown_submission(
            "sub-1",
            resolved_status="SUBMITTED",
            external_ticket_id="EXT-42",
        )
        assert reconciled_ok.status == "SUBMITTED"
        assert reconciled_ok.external_ticket_id == "EXT-42"

        with pytest.raises(ValueError, match="expected 'SUBMIT_UNKNOWN'"):
            store.reconcile_unknown_submission("sub-1", resolved_status="SUBMIT_FAILED")

        reconciled_fail = store.reconcile_unknown_submission(
            "sub-2",
            resolved_status="SUBMIT_FAILED",
            error_code="OPERATOR_MARKED_FAILED",
        )
        assert reconciled_fail.status == "SUBMIT_FAILED"
        assert reconciled_fail.error_code == "OPERATOR_MARKED_FAILED"

        assert store.list_unknown_submissions(limit=10) == []

        with sqlite3.connect(str(db_path)) as conn:
            chat_states = dict(
                conn.execute("SELECT chat_id, state FROM chat_sessions").fetchall()
            )
            vc_states = dict(
                conn.execute("SELECT conversation_id, state FROM vehicle_contexts").fetchall()
            )
        assert chat_states == {"chat-1": "SUBMITTED", "chat-2": "SUBMIT_FAILED"}
        assert vc_states == {"conv-1": "SUBMITTED", "conv-2": "SUBMIT_FAILED"}
    finally:
        store.close_all()
