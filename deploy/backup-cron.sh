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

cleanup_sqlite_sidecars() {
    local base="$1"
    rm -f "${base}-wal" "${base}-shm" "${base}-journal"
}

cleanup_sqlite_artifacts() {
    local base="$1"
    rm -f "${base}" "${base}-wal" "${base}-shm" "${base}-journal" "${base}.sha256"
}

cleanup_backup_staging() {
    local staging_path="$1"
    local staging_dir staging_name
    staging_dir="$(dirname "${staging_path}")"
    staging_name="$(basename "${staging_path}")"
    cleanup_sqlite_artifacts "${staging_path}"
    rm -f "${staging_dir}/.${staging_name}."*
}

verify_sqlite() {
    local target="$1"
    local mode="${2:-auto}"
    "${PYTHON_BIN}" -X utf8 -B - "${target}" "${mode}" "${SQLITE_PATH}" <<'PY'
import hashlib
import sqlite3
import sys
from pathlib import Path

db_path = Path(sys.argv[1])
mode = sys.argv[2]
active_db_arg = sys.argv[3]

if not db_path.is_file() or db_path.stat().st_size == 0:
    print(f"ERROR: SQLite file missing or empty: {db_path}", file=sys.stderr)
    sys.exit(1)

sha_path = Path(f"{db_path}.sha256")
if sha_path.is_file():
    raw_sha = sha_path.read_text(encoding="utf-8", errors="replace").strip()
    tokens = raw_sha.split()
    if not tokens or len(tokens[0]) != 64 or any(c not in "0123456789abcdefABCDEF" for c in tokens[0]):
        print(f"ERROR: invalid checksum file: {sha_path}", file=sys.stderr)
        sys.exit(1)
    expected = tokens[0].lower()
    digest = hashlib.sha256()
    with db_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        print(f"ERROR: SHA-256 mismatch for {db_path}", file=sys.stderr)
        sys.exit(1)

wal_path = Path(f"{db_path}-wal")
shm_path = Path(f"{db_path}-shm")
journal_path = Path(f"{db_path}-journal")

has_nonempty_wal = wal_path.is_file() and wal_path.stat().st_size > 0
has_nonempty_journal = journal_path.is_file() and journal_path.stat().st_size > 0

is_active_db = False
if active_db_arg:
    is_active_db = db_path.resolve(strict=False) == Path(active_db_arg).resolve(strict=False)

has_any_sidecar = wal_path.exists() or shm_path.exists() or journal_path.exists()

if mode == "snapshot":
    if has_nonempty_wal or has_nonempty_journal:
        print(f"ERROR: snapshot is not self-contained (non-empty WAL/journal): {db_path}", file=sys.stderr)
        sys.exit(1)
    use_immutable = True
else:
    use_immutable = (
        (not has_nonempty_wal)
        and (not has_nonempty_journal)
        and not (is_active_db and has_any_sidecar)
    )

query = "mode=ro&immutable=1" if use_immutable else "mode=ro"
uri = f"{db_path.resolve().as_uri()}?{query}"

try:
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
except sqlite3.Error as exc:
    print(f"ERROR: failed to open SQLite database {db_path}: {exc}", file=sys.stderr)
    sys.exit(1)

try:
    integrity_rows = [str(row[0]) for row in conn.execute("PRAGMA integrity_check").fetchall()]
    if integrity_rows != ["ok"]:
        print(f"ERROR: PRAGMA integrity_check failed for {db_path}: {integrity_rows}", file=sys.stderr)
        sys.exit(1)
    fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
    if fk_rows:
        print(
            f"ERROR: PRAGMA foreign_key_check failed for {db_path}: {len(fk_rows)} violation(s)",
            file=sys.stderr,
        )
        sys.exit(1)
except sqlite3.Error as exc:
    print(f"ERROR: SQLite verification failed for {db_path}: {exc}", file=sys.stderr)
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
digest = hashlib.sha256()
with db_path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(65536), b""):
        digest.update(chunk)
Path(f"{db_path}.sha256").write_text(f"{digest.hexdigest()}  {db_path.name}\n", encoding="utf-8")
PY
}

prune_backups() {
    "${PYTHON_BIN}" -X utf8 -B - "${BACKUP_DIR}" "${RETENTION_DAYS}" "${MAX_COUNT}" "${SQLITE_PATH}" <<'PY'
import re
import sys
import time
from pathlib import Path

backup_dir = Path(sys.argv[1])
retention_days = max(1, int(sys.argv[2]))
max_count = max(1, int(sys.argv[3]))
active_db_arg = sys.argv[4]

if not backup_dir.is_dir():
    sys.exit(0)

protected_paths: set[Path] = set()
if active_db_arg:
    active_db = Path(active_db_arg)
    for candidate in (
        active_db,
        Path(f"{active_db}-wal"),
        Path(f"{active_db}-shm"),
        Path(f"{active_db}-journal"),
    ):
        protected_paths.add(candidate.resolve(strict=False))


def _safe_unlink(path: Path) -> None:
    if path.is_dir() or path.is_symlink():
        return
    if path.resolve(strict=False) in protected_paths:
        return
    path.unlink(missing_ok=True)


snapshots = sorted(
    [
        p
        for p in backup_dir.glob("digital_mechanic_*.sqlite3")
        if p.is_file() and not p.is_symlink() and p.resolve(strict=False) not in protected_paths
    ],
    key=lambda p: (p.stat().st_mtime, p.name),
    reverse=True,
)
cutoff = time.time() - (retention_days * 86400)

kept_snapshot_names: set[str] = set()
for idx, snap in enumerate(snapshots):
    if idx == 0 or (idx < max_count and snap.stat().st_mtime >= cutoff):
        kept_snapshot_names.add(snap.name)
        continue
    for suffix in ("", ".sha256", "-wal", "-shm", "-journal"):
        _safe_unlink(Path(f"{snap}{suffix}"))

temp_remnant_re = re.compile(
    r"^(?:\.{1,2}digital_mechanic_.*\.sqlite3\.tmp(?:\.[^/\\]+)?|.*\.sqlite3\.restore\.tmp\.[^/\\]+)(?:-wal|-shm|-journal|\.sha256)?$"
)
snapshot_sidecar_re = re.compile(r"^(digital_mechanic_.*\.sqlite3)(\.sha256|-wal|-shm|-journal)$")

for entry in list(backup_dir.iterdir()):
    if entry.is_dir() or entry.is_symlink():
        continue
    if entry.resolve(strict=False) in protected_paths:
        continue
    name = entry.name
    if temp_remnant_re.match(name):
        _safe_unlink(entry)
        continue
    match = snapshot_sidecar_re.match(name)
    if not match:
        continue
    base_name, suffix = match.group(1), match.group(2)
    base_path = backup_dir / base_name
    if base_name not in kept_snapshot_names and not base_path.exists():
        _safe_unlink(entry)
    elif suffix in ("-wal", "-shm", "-journal") and base_name in kept_snapshot_names:
        wal_path = Path(f"{base_path}-wal")
        journal_path = Path(f"{base_path}-journal")
        has_nonempty_wal = wal_path.is_file() and wal_path.stat().st_size > 0
        has_nonempty_journal = journal_path.is_file() and journal_path.stat().st_size > 0
        if not has_nonempty_wal and not has_nonempty_journal:
            _safe_unlink(entry)
PY
}

prune_restore_remnants() {
    local target_db="$1"
    "${PYTHON_BIN}" -X utf8 -B - "${target_db}" "${SQLITE_PATH}" <<'PY'
import sys
from pathlib import Path

target_db = Path(sys.argv[1])
active_db_arg = sys.argv[2]
target_dir = target_db.parent

if not target_dir.is_dir():
    sys.exit(0)

protected_paths: set[Path] = set()
for base in (target_db, Path(active_db_arg) if active_db_arg else None):
    if base is None:
        continue
    for candidate in (
        base,
        Path(f"{base}-wal"),
        Path(f"{base}-shm"),
        Path(f"{base}-journal"),
    ):
        protected_paths.add(candidate.resolve(strict=False))

prefix = f"{target_db.name}.restore.tmp."
for entry in list(target_dir.iterdir()):
    if entry.is_dir() or entry.is_symlink():
        continue
    if entry.resolve(strict=False) in protected_paths:
        continue
    if entry.name.startswith(prefix):
        entry.unlink(missing_ok=True)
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
    local state_cli_supported=0

    cleanup_backup_staging "${staging}"

    if [[ -f "${state_cli}" ]]; then
        local help_text=""
        if help_text="$("${PYTHON_BIN}" -X utf8 -B "${state_cli}" backup --help 2>/dev/null)"; then
            if [[ "${help_text}" == *"--db"* && "${help_text}" == *"--output"* ]]; then
                state_cli_supported=1
            fi
        fi
    fi

    if [[ "${state_cli_supported}" -eq 1 ]]; then
        local state_rc=0
        "${PYTHON_BIN}" -X utf8 -B "${state_cli}" backup --db "${SQLITE_PATH}" --output "${staging}" || state_rc=$?
        if [[ "${state_rc}" -ne 0 ]]; then
            echo "ERROR: ${state_cli} backup failed with exit code ${state_rc}" >&2
            cleanup_backup_staging "${staging}"
            return 1
        fi
    else
        if ! "${PYTHON_BIN}" -X utf8 -B - "${SQLITE_PATH}" "${staging}" <<'PY'
import sqlite3
import sys
from pathlib import Path

src_path = Path(sys.argv[1])
dst_path = Path(sys.argv[2])
dst_path.parent.mkdir(parents=True, exist_ok=True)

src = sqlite3.connect(str(src_path), timeout=5.0, isolation_level=None)
dst = sqlite3.connect(str(dst_path), timeout=5.0, isolation_level=None)
try:
    src.execute("PRAGMA busy_timeout = 5000")
    src.backup(dst)
finally:
    dst.close()
    src.close()
PY
        then
            echo "ERROR: inline SQLite backup failed for ${SQLITE_PATH}" >&2
            cleanup_backup_staging "${staging}"
            return 1
        fi
    fi

    if [[ -s "${staging}-wal" || -s "${staging}-journal" ]]; then
        echo "ERROR: staged backup is not self-contained (non-empty WAL/journal): ${staging}" >&2
        cleanup_backup_staging "${staging}"
        return 1
    fi
    cleanup_sqlite_sidecars "${staging}"

    if ! verify_sqlite "${staging}" snapshot; then
        cleanup_backup_staging "${staging}"
        return 1
    fi

    if ! mv -f "${staging}" "${final}"; then
        cleanup_backup_staging "${staging}"
        return 1
    fi
    chmod 600 "${final}" 2>/dev/null || true

    if ! write_checksum "${final}"; then
        rm -f "${final}" "${final}.sha256"
        cleanup_backup_staging "${staging}"
        return 1
    fi
    chmod 600 "${final}.sha256" 2>/dev/null || true

    cleanup_backup_staging "${staging}"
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

    if ! verify_sqlite "${source_backup}" auto; then
        return 1
    fi

    local target_dir
    target_dir="$(dirname "${target_db}")"
    mkdir -p "${target_dir}"

    local staged="${target_db}.restore.tmp.$$"
    cleanup_sqlite_artifacts "${staged}"

    if ! "${PYTHON_BIN}" -X utf8 -B - "${source_backup}" "${staged}" <<'PY'
import sqlite3
import sys
from pathlib import Path

src_path = Path(sys.argv[1])
dst_path = Path(sys.argv[2])
dst_path.parent.mkdir(parents=True, exist_ok=True)

wal_path = Path(f"{src_path}-wal")
journal_path = Path(f"{src_path}-journal")
has_nonempty_wal = wal_path.is_file() and wal_path.stat().st_size > 0
has_nonempty_journal = journal_path.is_file() and journal_path.stat().st_size > 0
query = "mode=ro" if (has_nonempty_wal or has_nonempty_journal) else "mode=ro&immutable=1"
src_uri = f"{src_path.resolve().as_uri()}?{query}"

src = sqlite3.connect(src_uri, uri=True, timeout=5.0)
dst = sqlite3.connect(str(dst_path), timeout=5.0, isolation_level=None)
try:
    src.backup(dst)
finally:
    dst.close()
    src.close()
PY
    then
        echo "ERROR: failed to stage restore from ${source_backup}" >&2
        cleanup_sqlite_artifacts "${staged}"
        return 1
    fi

    if [[ -s "${staged}-wal" || -s "${staged}-journal" ]]; then
        echo "ERROR: staged restore is not self-contained (non-empty WAL/journal): ${staged}" >&2
        cleanup_sqlite_artifacts "${staged}"
        return 1
    fi
    cleanup_sqlite_sidecars "${staged}"

    if ! verify_sqlite "${staged}" snapshot; then
        cleanup_sqlite_artifacts "${staged}"
        return 1
    fi

    rm -f "${target_db}-wal" "${target_db}-shm" "${target_db}-journal"
    if ! mv -f "${staged}" "${target_db}"; then
        cleanup_sqlite_artifacts "${staged}"
        return 1
    fi
    cleanup_sqlite_artifacts "${staged}"
    chmod 600 "${target_db}" 2>/dev/null || true

    if ! verify_sqlite "${target_db}" snapshot; then
        return 1
    fi
    prune_restore_remnants "${target_db}"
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
        verify_sqlite "$1" auto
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
