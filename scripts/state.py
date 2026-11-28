"""Operational CLI for SQLite WAL backup, integrity checks, restore verification, and recovery."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.state_store import SQLiteStateStore  # noqa: E402
from config.settings import Settings  # noqa: E402

EXPECTED_TABLES: frozenset[str] = frozenset(
    {
        "chat_sessions",
        "chat_messages",
        "operator_sessions",
        "vehicle_contexts",
        "ticket_drafts",
        "ticket_submissions",
        "llm_attempts",
        "support_events",
    }
)
EXPECTED_TRIGGERS: frozenset[str] = frozenset(
    {
        "trg_sessions_monotonic_cv",
        "trg_drafts_monotonic_version",
        "trg_submissions_terminal_immutable",
        "trg_submissions_no_delete",
    }
)
EXPECTED_INDEXES: frozenset[str] = frozenset(
    {
        "uq_submissions_vehicle_session_active_or_terminal",
        "uq_submissions_idempotency_key_active_or_terminal",
        "idx_chat_sessions_token_hash",
        "idx_submissions_vehicle",
        "idx_messages_chat",
        "idx_attempts_scenario",
    }
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def check_integrity(db_path: Path) -> dict[str, Any]:
    """Verify SQLite integrity, foreign keys, required schema objects, and table row counts."""
    if not db_path.is_file():
        return {
            "ok": False,
            "db_path": str(db_path),
            "error": f"Database file not found: {db_path}",
        }

    conn = _open_readonly(db_path)
    try:
        integrity_rows = [str(row[0]) for row in conn.execute("PRAGMA integrity_check").fetchall()]
        fk_rows = [dict(row) for row in conn.execute("PRAGMA foreign_key_check").fetchall()]

        tables = {
            str(row["name"])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        triggers = {
            str(row["name"])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
        }
        indexes = {
            str(row["name"])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
        }

        missing_tables = sorted(EXPECTED_TABLES - tables)
        missing_triggers = sorted(EXPECTED_TRIGGERS - triggers)
        missing_indexes = sorted(EXPECTED_INDEXES - indexes)

        row_counts: dict[str, int] = {}
        for table in sorted(EXPECTED_TABLES & tables):
            count_row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
            row_counts[table] = int(count_row["n"]) if count_row is not None else 0

        ok = (
            integrity_rows == ["ok"]
            and not fk_rows
            and not missing_tables
            and not missing_triggers
            and not missing_indexes
        )
        return {
            "ok": ok,
            "db_path": str(db_path),
            "integrity_check": integrity_rows,
            "foreign_key_errors": len(fk_rows),
            "missing_tables": missing_tables,
            "missing_triggers": missing_triggers,
            "missing_indexes": missing_indexes,
            "row_counts": row_counts,
        }
    finally:
        conn.close()


def online_backup(db_path: Path, output_path: Path, *, verify: bool = True) -> dict[str, Any]:
    """Perform an atomic online WAL-safe SQLite backup using sqlite3.Connection.backup."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Source database not found: {db_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    src_conn = _open_readonly(db_path)
    dst_conn = sqlite3.connect(str(tmp_path), timeout=5.0, isolation_level=None)
    try:
        src_conn.backup(dst_conn)
    except Exception:
        dst_conn.close()
        src_conn.close()
        tmp_path.unlink(missing_ok=True)
        raise
    else:
        dst_conn.close()
        src_conn.close()

    try:
        os.replace(tmp_path, output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    report: dict[str, Any] = {
        "ok": True,
        "source_db": str(db_path),
        "backup_path": str(output_path),
        "backup_bytes": output_path.stat().st_size,
        "backup_sha256": _file_sha256(output_path),
    }
    if verify:
        integrity = check_integrity(output_path)
        report["integrity"] = integrity
        report["ok"] = bool(integrity["ok"])
    return report


def restore_backup(backup_path: Path, target_path: Path, *, force: bool = False) -> dict[str, Any]:
    """Verify a backup and restore it cleanly to target_path via sqlite3.Connection.backup."""
    if not backup_path.is_file():
        raise FileNotFoundError(f"Backup file not found: {backup_path}")
    if target_path.exists() and not force:
        raise FileExistsError(f"Target database already exists (use --force to overwrite): {target_path}")

    source_integrity = check_integrity(backup_path)
    if not source_integrity["ok"]:
        return {
            "ok": False,
            "backup_path": str(backup_path),
            "target_path": str(target_path),
            "error": "Backup failed integrity check before restore",
            "source_integrity": source_integrity,
        }

    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".restore.tmp",
        dir=str(target_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    src_conn = _open_readonly(backup_path)
    dst_conn = sqlite3.connect(str(tmp_path), timeout=5.0, isolation_level=None)
    try:
        src_conn.backup(dst_conn)
    except Exception:
        dst_conn.close()
        src_conn.close()
        tmp_path.unlink(missing_ok=True)
        raise
    else:
        dst_conn.close()
        src_conn.close()

    for suffix in ("-wal", "-shm"):
        Path(f"{target_path}{suffix}").unlink(missing_ok=True)
    os.replace(tmp_path, target_path)

    restored_integrity = check_integrity(target_path)
    return {
        "ok": bool(restored_integrity["ok"]),
        "backup_path": str(backup_path),
        "target_path": str(target_path),
        "restored_sha256": _file_sha256(target_path),
        "integrity": restored_integrity,
    }


def recover_orphans(db_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Audit or recover orphaned SUBMITTING rows and sessions into SUBMIT_UNKNOWN."""
    if not db_path.is_file():
        return {
            "ok": False,
            "db_path": str(db_path),
            "error": f"Database file not found: {db_path}",
        }

    if dry_run:
        conn = _open_readonly(db_path)
        try:
            sub_row = conn.execute(
                "SELECT COUNT(*) AS n FROM ticket_submissions WHERE status = 'SUBMITTING'"
            ).fetchone()
            chat_row = conn.execute(
                "SELECT COUNT(*) AS n FROM chat_sessions WHERE state = 'SUBMITTING'"
            ).fetchone()
            return {
                "ok": True,
                "db_path": str(db_path),
                "dry_run": True,
                "orphaned_submissions": int(sub_row["n"]) if sub_row is not None else 0,
                "orphaned_sessions": int(chat_row["n"]) if chat_row is not None else 0,
                "recovered_count": 0,
            }
        finally:
            conn.close()

    settings = Settings(_env_file=None)
    store = SQLiteStateStore(db_path, token_secret=settings.dm_token_secret)
    try:
        recovered_count = store.recover_orphaned_submissions()
    finally:
        store.close_all()

    integrity = check_integrity(db_path)
    return {
        "ok": bool(integrity["ok"]),
        "db_path": str(db_path),
        "dry_run": False,
        "recovered_count": recovered_count,
        "integrity": integrity,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SQLite WAL backup, integrity verification, restore, and orphan-recovery CLI."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    default_db = Settings(_env_file=None).dm_sqlite_path

    p_backup = subparsers.add_parser("backup", help="Create an online WAL-safe SQLite backup.")
    p_backup.add_argument("--db", type=Path, default=Path(default_db), help="Source SQLite DB path.")
    p_backup.add_argument("--output", type=Path, required=True, help="Destination backup file path.")
    p_backup.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip post-backup integrity verification.",
    )

    p_integrity = subparsers.add_parser(
        "integrity",
        help="Run PRAGMA integrity_check, foreign_key_check, and schema verification.",
    )
    p_integrity.add_argument("--db", type=Path, default=Path(default_db), help="SQLite DB path.")

    p_restore = subparsers.add_parser(
        "restore",
        help="Verify and restore a SQLite backup to a target path.",
    )
    p_restore.add_argument("--backup", type=Path, required=True, help="Verified backup SQLite path.")
    p_restore.add_argument("--target", type=Path, required=True, help="Destination SQLite DB path.")
    p_restore.add_argument(
        "--force",
        action="store_true",
        help="Overwrite target database if it already exists.",
    )

    p_recover = subparsers.add_parser(
        "recover",
        help="Audit or recover orphaned SUBMITTING submissions to SUBMIT_UNKNOWN.",
    )
    p_recover.add_argument("--db", type=Path, default=Path(default_db), help="SQLite DB path.")
    p_recover.add_argument(
        "--dry-run",
        action="store_true",
        help="Report orphaned rows without modifying the database.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "backup":
            result = online_backup(args.db, args.output, verify=not args.no_verify)
        elif args.command == "integrity":
            result = check_integrity(args.db)
        elif args.command == "restore":
            result = restore_backup(args.backup, args.target, force=args.force)
        elif args.command == "recover":
            result = recover_orphans(args.db, dry_run=args.dry_run)
        else:
            parser.error(f"Unsupported command: {args.command}")
            return 2
    except (FileNotFoundError, FileExistsError, sqlite3.Error) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
