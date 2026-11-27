#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${DM_APP_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
SQLITE_PATH="${DM_SQLITE_PATH:-/data/state/digital_mechanic.sqlite3}"
BACKUP_DIR="${DM_BACKUP_DIR:-/data/backups}"
RETENTION_DAYS="${DM_BACKUP_RETENTION_DAYS:-14}"
MAX_COUNT="${DM_BACKUP_MAX_COUNT:-48}"
INTERVAL_SECONDS="${DM_BACKUP_INTERVAL_SECONDS:-21600}"

resolve_python() {
    if [[ -n "${DM_PYTHON_BIN:-}" ]]; then
        printf '%s\n' "${DM_PYTHON_BIN}"
        return 0
    fi
    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return 0
    fi
    if command -v python >/dev/null 2>&1; then
        command -v python
        return 0
    fi
    echo "ERROR: Python interpreter not found." >&2
    return 1
}

PYTHON_BIN="$(resolve_python)"

verify_sqlite() {
    local target="$1"
    "${PYTHON_BIN}" -X utf8 -B - "${target}" <<'PY'
import hashlib
import sqlite3
import sys
from pathlib import Path

db_path = Path(sys.argv[1])
if not db_path.is_file() or db_path.stat().st_size == 0:
    print(f"ERROR: SQLite file missing or empty: {db_path}", file=sys.stderr)
    sys.exit(1)

sha_path = Path(f"{db_path}.sha256")
if sha_path.is_file():
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256(db_path.read_bytes()).hexdigest()
    if actual != expected:
        print(f"ERROR: SHA-256 mismatch for {db_path}", file=sys.stderr)
        sys.exit(1)

conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
try:
    row = conn.execute("PRAGMA integrity_check").fetchone()
    if not row or row[0] != "ok":
        print(f"ERROR: PRAGMA integrity_check failed for {db_path}: {row}", file=sys.stderr)
        sys.exit(1)
finally:
    conn.close()
PY
}

write_checksum() {
    local target="$1"
    "${PYTHON_BIN}" -X utf8 -B - "${target}" <<'PY'
import hashlib
import sys
from pathlib import Path

db_path = Path(sys.argv[1])
digest = hashlib.sha256(db_path.read_bytes()).hexdigest()
Path(f"{db_path}.sha256").write_text(f"{digest}  {db_path.name}\n", encoding="utf-8")
PY
}

prune_backups() {
    "${PYTHON_BIN}" -X utf8 -B - "${BACKUP_DIR}" "${RETENTION_DAYS}" "${MAX_COUNT}" <<'PY'
import sys
import time
from pathlib import Path

backup_dir = Path(sys.argv[1])
retention_days = max(1, int(sys.argv[2]))
max_count = max(1, int(sys.argv[3]))

snapshots = sorted(
    backup_dir.glob("digital_mechanic_*.sqlite3"),
    key=lambda p: (p.stat().st_mtime, p.name),
    reverse=True,
)
cutoff = time.time() - (retention_days * 86400)

for idx, snap in enumerate(snapshots):
    if idx == 0:
        continue
    if idx >= max_count or snap.stat().st_mtime < cutoff:
        snap.unlink(missing_ok=True)
        Path(f"{snap}.sha256").unlink(missing_ok=True)
PY
}

run_backup() {
    if [[ ! -f "${SQLITE_PATH}" ]]; then
        echo "ERROR: SQLite database not found at ${SQLITE_PATH}" >&2
        return 1
    fi

    mkdir -p "${BACKUP_DIR}"
    local ts
    ts="$(date -u +%Y%m%dT%H%M%S%NZ 2>/dev/null || "${PYTHON_BIN}" -X utf8 -B -c "from datetime import datetime, timezone; print(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))")"
    if [[ "${ts}" == *"%N"* ]]; then
        ts="$("${PYTHON_BIN}" -X utf8 -B -c "from datetime import datetime, timezone; print(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))")"
    fi

    local staging="${BACKUP_DIR}/.digital_mechanic_${ts}.sqlite3.tmp"
    local final="${BACKUP_DIR}/digital_mechanic_${ts}.sqlite3"
    local state_cli="${APP_DIR}/scripts/state.py"
    local used_state_cli=0

    rm -f "${staging}" "${staging}.sha256"

    if [[ -f "${state_cli}" ]]; then
        local help_text=""
        help_text="$("${PYTHON_BIN}" -X utf8 -B "${state_cli}" backup --help 2>/dev/null || true)"
        if [[ "${help_text}" == *"--db"* && "${help_text}" == *"--output"* ]]; then
            if "${PYTHON_BIN}" -X utf8 -B "${state_cli}" backup --db "${SQLITE_PATH}" --output "${staging}"; then
                used_state_cli=1
            fi
        fi
    fi

    if [[ "${used_state_cli}" -eq 0 ]]; then
        "${PYTHON_BIN}" -X utf8 -B - "${SQLITE_PATH}" "${staging}" <<'PY'
import sqlite3
import sys
from pathlib import Path

src_path = Path(sys.argv[1])
dst_path = Path(sys.argv[2])
dst_path.parent.mkdir(parents=True, exist_ok=True)

src = sqlite3.connect(str(src_path), timeout=5.0, isolation_level=None)
dst = sqlite3.connect(str(dst_path), timeout=5.0)
try:
    src.execute("PRAGMA busy_timeout = 5000")
    src.backup(dst)
    dst.commit()
finally:
    dst.close()
    src.close()
PY
    fi

    if ! verify_sqlite "${staging}"; then
        rm -f "${staging}" "${staging}.sha256"
        return 1
    fi

    mv -f "${staging}" "${final}"
    chmod 600 "${final}" 2>/dev/null || true
    write_checksum "${final}"
    chmod 600 "${final}.sha256" 2>/dev/null || true
    prune_backups

    echo "OK: backup verified at ${final}"
}

run_restore() {
    local source_backup="${1:-}"
    local target_db="${2:-${SQLITE_PATH}}"

    if [[ -z "${source_backup}" ]]; then
        echo "ERROR: restore requires a backup file path." >&2
        return 1
    fi

    verify_sqlite "${source_backup}"

    local target_dir
    target_dir="$(dirname "${target_db}")"
    mkdir -p "${target_dir}"

    local staged="${target_db}.restore.tmp.$$"
    rm -f "${staged}"

    "${PYTHON_BIN}" -X utf8 -B - "${source_backup}" "${staged}" <<'PY'
import sqlite3
import sys

src = sqlite3.connect(sys.argv[1], timeout=5.0)
dst = sqlite3.connect(sys.argv[2], timeout=5.0)
try:
    src.backup(dst)
    dst.commit()
finally:
    dst.close()
    src.close()
PY

    if ! verify_sqlite "${staged}"; then
        rm -f "${staged}"
        return 1
    fi

    rm -f "${target_db}-wal" "${target_db}-shm"
    mv -f "${staged}" "${target_db}"
    chmod 600 "${target_db}" 2>/dev/null || true
    verify_sqlite "${target_db}"
    echo "OK: restored ${target_db} from ${source_backup}"
}

run_loop() {
    trap 'exit 0' TERM INT
    while true; do
        if [[ -f "${SQLITE_PATH}" ]]; then
            run_backup || echo "WARN: backup cycle failed; will retry after ${INTERVAL_SECONDS}s" >&2
        else
            echo "INFO: waiting for SQLite database at ${SQLITE_PATH}"
        fi
        sleep "${INTERVAL_SECONDS}" &
        wait $! || true
    done
}

usage() {
    echo "Usage: $0 [backup|verify <backup_path>|restore <backup_path> [target_db]|loop]" >&2
}

ACTION="${1:-backup}"
case "${ACTION}" in
    backup)
        run_backup
        ;;
    verify)
        shift || true
        if [[ $# -lt 1 ]]; then
            usage
            exit 2
        fi
        verify_sqlite "$1"
        echo "OK: integrity verified for $1"
        ;;
    restore)
        shift || true
        if [[ $# -lt 1 ]]; then
            usage
            exit 2
        fi
        run_restore "$1" "${2:-${SQLITE_PATH}}"
        ;;
    loop)
        run_loop
        ;;
    *)
        usage
        exit 2
        ;;
esac
