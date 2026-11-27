"""Static and local runtime deployment verification tests (T-DEP-01..T-DEP-04)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from backend.state_store import SQLiteStateStore
from config.settings import Settings
from contracts.models import ChatMessage, SessionState
from scripts import license_gate

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPLOY_DIR = REPO_ROOT / "deploy"
DOCKERFILE_PATH = DEPLOY_DIR / "Dockerfile"
COMPOSE_BASE_PATH = DEPLOY_DIR / "compose.yaml"
COMPOSE_CUSTOMER_PATH = DEPLOY_DIR / "compose.customer.yaml"
COMPOSE_PROD_PATH = DEPLOY_DIR / "compose.prod.yaml"
CADDYFILE_PATH = DEPLOY_DIR / "Caddyfile"
BACKUP_SCRIPT_PATH = DEPLOY_DIR / "backup-cron.sh"

_DEPLOY_FILES: tuple[Path, ...] = (
    DOCKERFILE_PATH,
    COMPOSE_BASE_PATH,
    COMPOSE_CUSTOMER_PATH,
    COMPOSE_PROD_PATH,
    CADDYFILE_PATH,
    BACKUP_SCRIPT_PATH,
)

_BANNED_DOCKER_TOKENS: tuple[str, ...] = (
    "pymupdf",
    "fitz",
    "reportlab",
    "rapidocr",
)


def _split_dockerfile_stages(text: str) -> dict[str, list[str]]:
    stages: dict[str, list[str]] = {}
    current_stage: str | None = None
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.match(r"^FROM\s+\S+(?:\s+AS\s+([A-Za-z0-9_.-]+))?", stripped, re.IGNORECASE)
        if match:
            current_stage = (match.group(1) or f"stage_{len(stages)}").lower()
            stages[current_stage] = [stripped]
        elif current_stage is not None:
            stages[current_stage].append(stripped)
    return stages


def _extract_dockerfile_healthcheck_script(text: str) -> str:
    collapsed = re.sub(r"\\\r?\n\s*", " ", text)
    for line in collapsed.splitlines():
        stripped = line.strip()
        if not stripped.upper().startswith("HEALTHCHECK "):
            continue
        cmd_index = stripped.upper().find("CMD ")
        if cmd_index < 0:
            continue
        cmd_raw = stripped[cmd_index + 4 :].strip()
        cmd_list = json.loads(cmd_raw)
        assert isinstance(cmd_list, list)
        assert "-c" in cmd_list
        return str(cmd_list[cmd_list.index("-c") + 1])
    raise AssertionError("HEALTHCHECK CMD with inline Python script not found in deploy/Dockerfile")


def _find_bash() -> str | None:
    candidates: list[str] = []
    if os.name == "nt":
        candidates.extend(
            [
                r"C:\Program Files\Git\bin\bash.exe",
                r"C:\Program Files\Git\usr\bin\bash.exe",
            ]
        )
    else:
        candidates.extend(["/bin/bash", "/usr/bin/bash"])

    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate

    found = shutil.which("bash")
    if found and os.name == "nt" and "system32" in found.lower():
        return None
    return found


def _docker_compose_config_json(compose_files: tuple[Path, ...], profiles: tuple[str, ...] = ()) -> dict[str, Any]:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        pytest.skip("docker CLI is not installed in this environment")

    cmd: list[str] = [docker_bin, "compose"]
    for compose_file in compose_files:
        cmd.extend(["-f", str(compose_file)])
    for profile in profiles:
        cmd.extend(["--profile", profile])
    cmd.extend(["config", "--format", "json"])

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, f"docker compose config failed:\n{proc.stderr}"
    parsed = json.loads(proc.stdout)
    assert isinstance(parsed, dict)
    return parsed


def _docker_daemon_available() -> bool:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False
    try:
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=5,
        )
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _read_git_blob(rel_posix: str) -> bytes | None:
    if not (REPO_ROOT / ".git").exists() or not shutil.which("git"):
        return None
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "-p", f"HEAD:{rel_posix}"],
        capture_output=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def test_t_dep_01_dockerfile_multistage_runtime_and_ingest_hygiene() -> None:
    """T-DEP-01: Multi-stage Dockerfile isolates slim non-root runtime from offline OCR ingest."""
    for path in _DEPLOY_FILES:
        assert path.is_file(), f"Missing required deployment artifact: {path}"
        rel_posix = path.relative_to(REPO_ROOT).as_posix()
        git_blob = _read_git_blob(rel_posix)
        if git_blob is not None:
            assert b"\r" not in git_blob, f"Committed Git blob for {rel_posix} must use LF line endings"
        if os.name != "nt":
            assert b"\r" not in path.read_bytes(), f"{path.name} must use LF line endings"

    dockerfile_text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    stages = _split_dockerfile_stages(dockerfile_text)
    assert list(stages.keys()) == ["runtime", "ingest"]

    runtime_text = "\n".join(stages["runtime"])
    runtime_lower = runtime_text.lower()
    ingest_text = "\n".join(stages["ingest"])
    ingest_lower = ingest_text.lower()

    base_match = re.match(r"^FROM\s+python:(\d+)\.(\d+)-slim\s+AS\s+runtime$", stages["runtime"][0])
    assert base_match is not None, f"Unexpected runtime base image: {stages['runtime'][0]}"
    assert (int(base_match.group(1)), int(base_match.group(2))) >= (3, 12)

    assert re.search(r"^COPY\s+\.\s+\.$", runtime_text, re.MULTILINE), "runtime must use COPY . ."
    assert "copy web" not in runtime_lower, "runtime must not hardcode optional directory copies"
    assert "requirements.txt" in runtime_text
    assert "requirements-ingest.in" not in runtime_lower
    assert "requirements-dev.in" not in runtime_lower
    assert "apt-get" not in runtime_lower

    for forbidden in (*_BANNED_DOCKER_TOKENS, "tesseract", "curl", "wget"):
        assert forbidden not in runtime_lower, f"Forbidden runtime dependency/tool {forbidden!r}"

    assert "sed -i 's/\\r$//' /app/deploy/backup-cron.sh" in runtime_text
    assert re.search(r"^USER\s+dm$", runtime_text, re.MULTILINE)
    assert re.search(
        r'^CMD\s+\["python",\s*"-X",\s*"utf8",\s*"-B",\s*"scripts/serve\.py"\]$',
        runtime_text,
        re.MULTILINE,
    )

    assert re.match(r"^FROM\s+runtime\s+AS\s+ingest$", stages["ingest"][0]) is not None
    assert "tesseract-ocr" in ingest_lower
    assert "tesseract-ocr-rus" in ingest_lower
    assert "tesseract-ocr-eng" in ingest_lower
    assert "requirements-ingest.in" in ingest_text
    assert re.search(r"^USER\s+dm$", ingest_text, re.MULTILINE)
    assert re.search(r"^HEALTHCHECK\s+NONE$", ingest_text, re.MULTILINE)
    assert re.search(
        r'^ENTRYPOINT\s+\["python",\s*"-X",\s*"utf8",\s*"-B",\s*"scripts/ingest_manuals\.py"\]$',
        ingest_text,
        re.MULTILINE,
    )
    for banned in _BANNED_DOCKER_TOKENS:
        assert banned not in ingest_lower, f"Banned ingest package {banned!r}"

    dockerignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required_ignore in (".git", ".env", "data", "tests", "*.pdf", "*.sqlite3", "*.webp"):
        assert required_ignore in dockerignore_lines

    assert license_gate.check_working_tree(REPO_ROOT) == []


def test_t_dep_02_compose_static_volume_overrides_and_customer_mocks(
    clean_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-DEP-02: Base, ingest, and customer compose topologies bind explicit volume paths and mocks."""
    base_text = COMPOSE_BASE_PATH.read_text(encoding="utf-8")
    customer_text = COMPOSE_CUSTOMER_PATH.read_text(encoding="utf-8")

    assert "target: runtime" in base_text
    assert "DM_SQLITE_PATH: /data/state/digital_mechanic.sqlite3" in base_text
    assert "DM_INDEX_DIR: /data/index" in base_text
    assert 'DM_MANUALS_DIR: ""' in base_text
    assert ":/data/index:ro" in base_text
    assert ":/data/state" in base_text
    assert "host.docker.internal:host-gateway" in base_text
    assert "127.0.0.1:${DM_PORT:-8000}:8000" in base_text
    assert "read_only: true" in base_text
    assert "no-new-privileges:true" in base_text
    assert "network_mode: none" in base_text
    assert ":/data/manuals:ro" in base_text
    assert "required: false" in base_text

    assert "mock-ml:" in customer_text
    assert "mock-toir:" in customer_text
    assert "working_dir: /inputs/mock" in customer_text
    assert 'command: ["uvicorn", "mock_ml.app:app", "--host", "0.0.0.0", "--port", "8001"]' in customer_text
    assert 'command: ["uvicorn", "mock_toir.app:app", "--host", "0.0.0.0", "--port", "8002"]' in customer_text
    assert ":/inputs/mock:ro" in customer_text
    assert "DM_ML_API_URL: http://mock-ml:8001" in customer_text
    assert "DM_TOIR_API_URL: http://mock-toir:8002" in customer_text
    assert "DM_VEHICLES_PATH: /inputs/mock/data/vehicles.json" in customer_text
    assert "DM_FAULT_TYPES_PATH: /inputs/mock/data/fault_types.json" in customer_text

    for name, value in (
        ("DM_SQLITE_PATH", "/data/state/digital_mechanic.sqlite3"),
        ("DM_INDEX_DIR", "/data/index"),
        ("DM_MANUALS_DIR", ""),
        ("DM_ML_API_URL", "http://mock-ml:8001"),
        ("DM_TOIR_API_URL", "http://mock-toir:8002"),
        ("DM_VEHICLES_PATH", "/inputs/mock/data/vehicles.json"),
        ("DM_FAULT_TYPES_PATH", "/inputs/mock/data/fault_types.json"),
    ):
        monkeypatch.setenv(name, value)

    settings = Settings(_env_file=None)
    assert settings.dm_sqlite_path == "/data/state/digital_mechanic.sqlite3"
    assert settings.dm_index_dir == "/data/index"
    assert settings.dm_manuals_dir == ""
    assert settings.dm_ml_api_url == "http://mock-ml:8001"
    assert settings.dm_toir_api_url == "http://mock-toir:8002"
    assert settings.dm_vehicles_path == "/inputs/mock/data/vehicles.json"
    assert settings.dm_fault_types_path == "/inputs/mock/data/fault_types.json"
    assert settings.dm_allow_external_manual_egress is False


def test_t_dep_02_docker_compose_cli_config_validation() -> None:
    """T-DEP-02 (Compose CLI): Validate merged base, customer, prod, and ingest topologies via docker compose."""
    base_cfg = _docker_compose_config_json((COMPOSE_BASE_PATH,))
    assert set(base_cfg["services"].keys()) == {"digital-mechanic"}
    app = base_cfg["services"]["digital-mechanic"]
    assert app["build"]["target"] == "runtime"
    assert Path(app["build"]["context"]).resolve() == REPO_ROOT.resolve()
    assert app["read_only"] is True
    assert "ALL" in app.get("cap_drop", [])
    assert "no-new-privileges:true" in app.get("security_opt", [])
    assert app["environment"]["DM_SQLITE_PATH"] == "/data/state/digital_mechanic.sqlite3"
    assert app["environment"]["DM_INDEX_DIR"] == "/data/index"
    assert app["environment"]["DM_MANUALS_DIR"] == ""
    assert "DM_TOKEN_SECRET" not in app["environment"]
    assert "DM_LLM_API_KEY" not in app["environment"]

    app_volumes = {v["target"]: v for v in app["volumes"]}
    assert set(app_volumes.keys()) == {"/data/index", "/data/state"}
    assert app_volumes["/data/index"].get("read_only") is True
    assert Path(app_volumes["/data/index"]["source"]).resolve() == (REPO_ROOT / "data" / "index").resolve()
    assert app_volumes["/data/state"].get("read_only") is not True
    assert Path(app_volumes["/data/state"]["source"]).resolve() == (REPO_ROOT / "data" / "state").resolve()
    assert "/data/manuals" not in app_volumes

    extra_hosts = app.get("extra_hosts", {})
    if isinstance(extra_hosts, dict):
        assert extra_hosts.get("host.docker.internal") in ("host-gateway", ["host-gateway"])
    else:
        assert any(
            entry in {"host.docker.internal:host-gateway", "host.docker.internal=host-gateway"}
            for entry in extra_hosts
        )

    assert len(app["ports"]) == 1
    assert app["ports"][0]["host_ip"] == "127.0.0.1"
    assert app["ports"][0]["target"] == 8000

    ingest_cfg = _docker_compose_config_json((COMPOSE_BASE_PATH,), profiles=("ingest",))
    assert {"digital-mechanic", "ingest"} == set(ingest_cfg["services"].keys())
    ingest = ingest_cfg["services"]["ingest"]
    assert ingest["build"]["target"] == "ingest"
    assert ingest["network_mode"] == "none"
    assert ingest["read_only"] is True
    ingest_volumes = {v["target"]: v for v in ingest["volumes"]}
    assert ingest_volumes["/data/manuals"].get("read_only") is True
    assert ingest_volumes["/data/index"].get("read_only") is not True

    customer_cfg = _docker_compose_config_json((COMPOSE_BASE_PATH, COMPOSE_CUSTOMER_PATH))
    assert set(customer_cfg["services"].keys()) == {"digital-mechanic", "mock-ml", "mock-toir"}
    for mock_name, expected_app, expected_port in (
        ("mock-ml", "mock_ml.app:app", "8001"),
        ("mock-toir", "mock_toir.app:app", "8002"),
    ):
        mock_svc = customer_cfg["services"][mock_name]
        assert mock_svc["working_dir"] == "/inputs/mock"
        assert mock_svc["command"] == ["uvicorn", expected_app, "--host", "0.0.0.0", "--port", expected_port]
        assert mock_svc["read_only"] is True
        mock_vols = {v["target"]: v for v in mock_svc["volumes"]}
        assert mock_vols["/inputs/mock"].get("read_only") is True
        assert Path(mock_vols["/inputs/mock"]["source"]).resolve() == (REPO_ROOT / "data" / "mock").resolve()
        assert not mock_svc.get("ports")

    customer_app = customer_cfg["services"]["digital-mechanic"]
    assert customer_app["environment"]["DM_ML_API_URL"] == "http://mock-ml:8001"
    assert customer_app["environment"]["DM_TOIR_API_URL"] == "http://mock-toir:8002"
    assert customer_app["environment"]["DM_VEHICLES_PATH"] == "/inputs/mock/data/vehicles.json"
    assert customer_app["environment"]["DM_FAULT_TYPES_PATH"] == "/inputs/mock/data/fault_types.json"
    customer_app_vols = {v["target"]: v for v in customer_app["volumes"]}
    assert customer_app_vols["/inputs/mock"].get("read_only") is True
    assert customer_app["depends_on"]["mock-ml"]["condition"] == "service_healthy"
    assert customer_app["depends_on"]["mock-toir"]["condition"] == "service_healthy"

    prod_cfg = _docker_compose_config_json((COMPOSE_BASE_PATH, COMPOSE_PROD_PATH))
    assert set(prod_cfg["services"].keys()) == {"digital-mechanic", "caddy", "backup"}
    prod_app = prod_cfg["services"]["digital-mechanic"]
    assert not prod_app.get("ports"), "Production topology must not expose digital-mechanic directly"

    caddy = prod_cfg["services"]["caddy"]
    assert caddy["restart"] == "unless-stopped"
    assert caddy["read_only"] is True
    assert "ALL" in caddy.get("cap_drop", [])
    assert "NET_BIND_SERVICE" in caddy.get("cap_add", [])
    assert caddy["environment"]["DM_DOMAIN"] == "localhost"
    assert "DM_TOKEN_SECRET" not in caddy["environment"]
    assert "DM_LLM_API_KEY" not in caddy["environment"]
    caddy_ports = {(p["target"], p["protocol"]) for p in caddy["ports"]}
    assert {(80, "tcp"), (443, "tcp")} <= caddy_ports
    caddy_vols = {v["target"]: v for v in caddy["volumes"]}
    assert caddy_vols["/etc/caddy/Caddyfile"].get("read_only") is True
    assert Path(caddy_vols["/etc/caddy/Caddyfile"]["source"]).resolve() == CADDYFILE_PATH.resolve()

    backup = prod_cfg["services"]["backup"]
    assert backup["network_mode"] == "none"
    assert backup["read_only"] is True
    assert backup["healthcheck"]["disable"] is True
    backup_vols = {v["target"]: v for v in backup["volumes"]}
    assert set(backup_vols.keys()) == {"/data/state", "/data/backups"}

    combined_cfg = _docker_compose_config_json((COMPOSE_BASE_PATH, COMPOSE_CUSTOMER_PATH, COMPOSE_PROD_PATH))
    assert set(combined_cfg["services"].keys()) == {
        "digital-mechanic",
        "mock-ml",
        "mock-toir",
        "caddy",
        "backup",
    }


def test_t_dep_03_stdlib_healthcheck_definition_and_live_probe() -> None:
    """T-DEP-03: Stdlib Python healthcheck probes /api/v1/health without curl and fails on unhealthy responses."""
    dockerfile_text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    compose_text = COMPOSE_BASE_PATH.read_text(encoding="utf-8")
    customer_text = COMPOSE_CUSTOMER_PATH.read_text(encoding="utf-8")

    hc_script = _extract_dockerfile_healthcheck_script(dockerfile_text)
    assert "urllib.request.urlopen" in hc_script
    assert "http://127.0.0.1:8000/api/v1/health" in hc_script
    assert "curl" not in hc_script.lower()
    assert "urllib.request.urlopen" in compose_text
    assert "http://127.0.0.1:8000/api/v1/health" in compose_text
    assert "curl" not in customer_text.lower()

    status_box = {"code": 200}

    class _HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/api/v1/health":
                payload = json.dumps({"status": "ok" if status_box["code"] == 200 else "degraded"}).encode("utf-8")
                self.send_response(status_box["code"])
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    probe_script = hc_script.replace("127.0.0.1:8000", f"127.0.0.1:{port}")

    try:
        healthy_proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe_script],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert healthy_proc.returncode == 0, healthy_proc.stderr

        status_box["code"] = 503
        unhealthy_proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe_script],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert unhealthy_proc.returncode != 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    closed_script = hc_script.replace("127.0.0.1:8000", f"127.0.0.1:{closed_port}")
    closed_proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "-c", closed_script],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert closed_proc.returncode != 0


def test_t_dep_04_prod_compose_and_caddyfile_hardening() -> None:
    """T-DEP-04: Caddyfile enforces DM_DOMAIN, anti-indexing headers, route blocking, and auth header stripping."""
    caddy_text = CADDYFILE_PATH.read_text(encoding="utf-8")
    prod_text = COMPOSE_PROD_PATH.read_text(encoding="utf-8")

    assert caddy_text.count("{") == caddy_text.count("}")
    assert "{$DM_DOMAIN}" in caddy_text
    assert "auto_https on" not in caddy_text

    for required_header in (
        'X-Robots-Tag "noindex, nofollow"',
        'Cache-Control "no-store"',
        'Referrer-Policy "no-referrer"',
        'X-Content-Type-Options "nosniff"',
        'X-Frame-Options "DENY"',
        "Strict-Transport-Security",
        "-Server",
    ):
        assert required_header in caddy_text, f"Missing security header directive: {required_header}"

    blocked_match = re.search(r"@blocked\s*\{\s*path\s+([^\n}]+)\s*\}", caddy_text, re.DOTALL)
    assert blocked_match is not None
    blocked_paths = set(blocked_match.group(1).split())
    for required_blocked in (
        "/docs",
        "/redoc",
        "/openapi.json",
        "/health",
        "/readyz",
        "/api/v1/integrations/status",
    ):
        assert required_blocked in blocked_paths, f"Internal/doc route not blocked: {required_blocked}"

    assert "/api/v1/health" not in blocked_paths, "/api/v1/health must remain reachable for UI capabilities"
    assert "/robots.txt" not in blocked_paths, "/robots.txt must remain reachable"

    route_idx = caddy_text.index("route {")
    respond_idx = caddy_text.index("respond @blocked 404")
    proxy_idx = caddy_text.index("reverse_proxy digital-mechanic:8000")
    assert route_idx < respond_idx < proxy_idx

    assert "header_up -Authorization" in caddy_text
    assert "basic_auth" in caddy_text
    assert "DM_BASIC_AUTH_USER" in caddy_text
    assert "DM_BASIC_AUTH_HASH" in caddy_text

    assert "caddy:" in prod_text
    assert "ports: !reset []" in prod_text
    assert "./Caddyfile:/etc/caddy/Caddyfile:ro" in prod_text
    assert "restart: unless-stopped" in prod_text
    assert "backup-cron.sh" in prod_text


def _prepare_backup_script(tmp_path: Path) -> tuple[str, Path]:
    bash_bin = _find_bash()
    if not bash_bin:
        pytest.skip("POSIX bash is not available in this environment")

    script_path = BACKUP_SCRIPT_PATH
    if os.name == "nt" and b"\r" in BACKUP_SCRIPT_PATH.read_bytes():
        script_path = tmp_path / "backup-cron-lf.sh"
        script_path.write_bytes(BACKUP_SCRIPT_PATH.read_bytes().replace(b"\r\n", b"\n"))
    return bash_bin, script_path


def _backup_env(
    db_path: Path,
    backup_dir: Path,
    app_dir: Path,
    *,
    max_count: int = 2,
    retention_days: int = 14,
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "DM_SQLITE_PATH": db_path.as_posix(),
            "DM_BACKUP_DIR": backup_dir.as_posix(),
            "DM_APP_DIR": app_dir.as_posix(),
            "DM_PYTHON_BIN": Path(sys.executable).as_posix(),
            "DM_BACKUP_RETENTION_DAYS": str(retention_days),
            "DM_BACKUP_MAX_COUNT": str(max_count),
        }
    )
    return env


def _run_backup_cli(
    bash_bin: str,
    script_path: Path,
    env: dict[str, str],
    *args: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [bash_bin, script_path.as_posix(), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )


def _assert_no_backup_orphans(backup_dir: Path, *, expected_snapshots: int | None = None) -> list[Path]:
    entries = sorted(backup_dir.iterdir(), key=lambda p: p.name)
    snapshots: list[Path] = []
    checksums: list[Path] = []
    for entry in entries:
        name = entry.name
        assert not name.startswith("."), f"Unexpected hidden file in backup_dir: {name}"
        assert ".tmp" not in name and ".restore.tmp." not in name, f"Leftover temp file in backup_dir: {name}"
        assert not name.endswith(("-wal", "-shm", "-journal")), f"Orphan SQLite sidecar in backup_dir: {name}"
        if name.startswith("digital_mechanic_") and name.endswith(".sqlite3"):
            snapshots.append(entry)
        elif name.startswith("digital_mechanic_") and name.endswith(".sqlite3.sha256"):
            checksums.append(entry)
        else:
            raise AssertionError(f"Unexpected artifact in backup_dir: {name}")

    assert {f"{snap.name}.sha256" for snap in snapshots} == {sha.name for sha in checksums}
    if expected_snapshots is not None:
        assert len(snapshots) == expected_snapshots
    return snapshots


def _seed_state_store(db_path: Path, *, keep_open: bool = False) -> tuple[SQLiteStateStore | None, list[str]]:
    store = SQLiteStateStore(db_path)
    chat_1, _token_1 = store.create_chat_session()
    chat_1 = store.transition_state(
        chat_1.chat_id,
        SessionState.SELECTED,
        expected_context_version=chat_1.context_version,
        increment_context=True,
        vehicle_id="M333YK47",
        session_id="S-0005",
        engine_model="ЯМЗ-236М2",
    )
    store.append_message(
        chat_1.chat_id,
        ChatMessage(
            message_id=0,
            chat_id=chat_1.chat_id,
            context_version=chat_1.context_version,
            role="user",
            content="Проверить давление впрыскивания форсунок.",
            correlation_id="corr-dep-1",
            created_at="2026-11-27T10:00:00Z",
        ),
    )
    chat_2, _token_2 = store.create_chat_session()
    chat_ids = [chat_1.chat_id, chat_2.chat_id]
    if keep_open:
        return store, chat_ids
    store.close_all()
    return None, chat_ids


def test_t_dep_04_backup_cron_syntax_and_sqlite_wal_roundtrip(tmp_path: Path) -> None:
    """T-DEP-04: backup-cron.sh passes bash syntax check and completes WAL backup, verify, restore, and pruning."""
    script_text = BACKUP_SCRIPT_PATH.read_text(encoding="utf-8")
    assert script_text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in script_text
    assert "umask 077" in script_text
    assert "PRAGMA integrity_check" in script_text
    assert "PRAGMA foreign_key_check" in script_text
    assert "scripts/state.py" in script_text

    bash_bin, script_path = _prepare_backup_script(tmp_path)

    syntax_proc = subprocess.run(
        [bash_bin, "-n", script_path.as_posix()],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=15,
    )
    assert syntax_proc.returncode == 0, f"bash -n failed:\n{syntax_proc.stderr}"

    state_dir = tmp_path / "state"
    backup_dir = tmp_path / "backups"
    state_dir.mkdir()
    db_path = state_dir / "digital_mechanic.sqlite3"
    _, expected_chat_ids = _seed_state_store(db_path, keep_open=False)

    env = _backup_env(db_path, backup_dir, REPO_ROOT, max_count=2)

    backup_1 = _run_backup_cli(bash_bin, script_path, env, "backup")
    assert backup_1.returncode == 0, f"backup failed:\n{backup_1.stdout}\n{backup_1.stderr}"

    snapshots = _assert_no_backup_orphans(backup_dir, expected_snapshots=1)
    first_snapshot = snapshots[0]
    checksum_file = Path(f"{first_snapshot}.sha256")
    expected_digest = hashlib.sha256(first_snapshot.read_bytes()).hexdigest()
    assert checksum_file.read_text(encoding="utf-8").startswith(expected_digest)

    verify_ok = _run_backup_cli(bash_bin, script_path, env, "verify", first_snapshot.as_posix())
    assert verify_ok.returncode == 0, verify_ok.stderr
    _assert_no_backup_orphans(backup_dir, expected_snapshots=1)

    corrupt_snapshot = backup_dir / "corrupt_snapshot.sqlite3"
    corrupt_snapshot.write_bytes(b"not-a-valid-sqlite-database")
    verify_bad = _run_backup_cli(bash_bin, script_path, env, "verify", corrupt_snapshot.as_posix())
    assert verify_bad.returncode != 0

    restore_bad = _run_backup_cli(
        bash_bin,
        script_path,
        env,
        "restore",
        corrupt_snapshot.as_posix(),
        db_path.as_posix(),
    )
    assert restore_bad.returncode != 0
    corrupt_snapshot.unlink()

    db_path.unlink()
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            sidecar.unlink()
    assert not db_path.exists()

    restore_ok = _run_backup_cli(bash_bin, script_path, env, "restore", first_snapshot.as_posix(), db_path.as_posix())
    assert restore_ok.returncode == 0, f"restore failed:\n{restore_ok.stdout}\n{restore_ok.stderr}"
    assert sorted(p.name for p in state_dir.iterdir()) == [db_path.name]
    _assert_no_backup_orphans(backup_dir, expected_snapshots=1)

    restored_store = SQLiteStateStore(db_path)
    try:
        loaded_1 = restored_store.get_chat_session(expected_chat_ids[0])
        loaded_2 = restored_store.get_chat_session(expected_chat_ids[1])
        assert loaded_1 is not None and loaded_1.state == SessionState.SELECTED
        assert loaded_1.vehicle_id == "M333YK47" and loaded_1.session_id == "S-0005"
        assert loaded_2 is not None and loaded_2.state == SessionState.IDLE
        assert len(restored_store.list_messages(expected_chat_ids[0])) == 1
    finally:
        restored_store.close_all()

    time.sleep(0.05)
    assert _run_backup_cli(bash_bin, script_path, env, "backup").returncode == 0
    time.sleep(0.05)
    assert _run_backup_cli(bash_bin, script_path, env, "backup").returncode == 0
    _assert_no_backup_orphans(backup_dir, expected_snapshots=2)

    # Verify scripts/state.py backup hook integration when present in DM_APP_DIR.
    fake_app_dir = tmp_path / "app_with_state_cli"
    (fake_app_dir / "scripts").mkdir(parents=True)
    marker_file = tmp_path / "state_cli_invoked.txt"
    (fake_app_dir / "scripts" / "state.py").write_text(
        "\n".join(
            [
                "import argparse, sqlite3",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "sub = parser.add_subparsers(dest='cmd', required=True)",
                "b = sub.add_parser('backup')",
                "b.add_argument('--db', required=True)",
                "b.add_argument('--output', required=True)",
                "args = parser.parse_args()",
                f"Path({marker_file.as_posix()!r}).write_text('called', encoding='utf-8')",
                "src = sqlite3.connect(args.db, isolation_level=None)",
                "dst = sqlite3.connect(args.output, isolation_level=None)",
                "src.backup(dst); dst.close(); src.close()",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hook_env = _backup_env(db_path, backup_dir, fake_app_dir, max_count=2)
    hook_proc = _run_backup_cli(bash_bin, script_path, hook_env, "backup")
    assert hook_proc.returncode == 0, f"state.py hook backup failed:\n{hook_proc.stderr}"
    assert marker_file.read_text(encoding="utf-8") == "called"
    _assert_no_backup_orphans(backup_dir, expected_snapshots=2)


def test_t_dep_04_backup_fails_closed_on_real_state_cli_fk_violation(tmp_path: Path) -> None:
    """T-DEP-04: backup-cron.sh fails closed with cleanup when scripts/state.py rejects an FK-corrupt database."""
    bash_bin, script_path = _prepare_backup_script(tmp_path)
    state_dir = tmp_path / "state"
    backup_dir = tmp_path / "backups"
    fresh_backup_dir = tmp_path / "backups_empty"
    state_dir.mkdir()
    db_path = state_dir / "digital_mechanic.sqlite3"

    store, _ = _seed_state_store(db_path, keep_open=True)
    assert store is not None
    try:
        env = _backup_env(db_path, backup_dir, REPO_ROOT, max_count=4)
        baseline_backup = _run_backup_cli(bash_bin, script_path, env, "backup")
        assert baseline_backup.returncode == 0, baseline_backup.stderr
        baseline_snapshots = _assert_no_backup_orphans(backup_dir, expected_snapshots=1)

        raw = sqlite3.connect(str(db_path), isolation_level=None)
        try:
            raw.execute("PRAGMA foreign_keys = OFF")
            raw.execute(
                """
                INSERT INTO chat_messages (
                    chat_id, context_version, role, content, correlation_id, created_at
                )
                VALUES ('missing-chat-fk', 1, 'user', 'orphan row', 'corr-fk', '2026-11-27T10:05:00Z')
                """
            )
            assert raw.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            assert len(raw.execute("PRAGMA foreign_key_check").fetchall()) == 1
        finally:
            raw.close()

        failed_backup = _run_backup_cli(bash_bin, script_path, env, "backup")
        assert failed_backup.returncode != 0, "backup must fail closed on foreign-key violation"
        assert "ERROR:" in failed_backup.stderr
        remaining_snapshots = _assert_no_backup_orphans(backup_dir, expected_snapshots=1)
        assert remaining_snapshots == baseline_snapshots

        empty_env = _backup_env(db_path, fresh_backup_dir, REPO_ROOT, max_count=4)
        failed_empty = _run_backup_cli(bash_bin, script_path, empty_env, "backup")
        assert failed_empty.returncode != 0
        assert list(fresh_backup_dir.iterdir()) == []
    finally:
        store.close_all()


def test_t_dep_04_state_cli_fail_closed_and_unavailable_fallback(tmp_path: Path) -> None:
    """T-DEP-04: Detected state CLI failures fail closed; fallback runs only when CLI is unavailable."""
    bash_bin, script_path = _prepare_backup_script(tmp_path)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    db_path = state_dir / "digital_mechanic.sqlite3"
    _seed_state_store(db_path, keep_open=False)

    # 1. Detected state.py returning non-zero must fail closed and clean staging/sidecar/inner temp artifacts.
    failing_app = tmp_path / "failing_state_app"
    (failing_app / "scripts").mkdir(parents=True)
    marker = tmp_path / "failing_state_called.txt"
    (failing_app / "scripts" / "state.py").write_text(
        "\n".join(
            [
                "import argparse, sys",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "sub = parser.add_subparsers(dest='cmd', required=True)",
                "b = sub.add_parser('backup')",
                "b.add_argument('--db', required=True)",
                "b.add_argument('--output', required=True)",
                "args = parser.parse_args()",
                f"Path({marker.as_posix()!r}).write_text('called', encoding='utf-8')",
                "out = Path(args.output)",
                "out.write_bytes(b'partial-invalid-snapshot')",
                "Path(f'{out}-wal').write_bytes(b'wal-fragment')",
                "Path(f'{out}-shm').write_bytes(b'shm-fragment')",
                "(out.parent / f'.{out.name}.inner.tmp').write_bytes(b'inner-temp')",
                "sys.exit(1)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    failing_backups = tmp_path / "backups_fail"
    fail_env = _backup_env(db_path, failing_backups, failing_app, max_count=4)
    fail_proc = _run_backup_cli(bash_bin, script_path, fail_env, "backup")
    assert fail_proc.returncode != 0
    assert "exit code 1" in fail_proc.stderr
    assert marker.read_text(encoding="utf-8") == "called"
    assert list(failing_backups.iterdir()) == []

    # 2. Absent scripts/state.py uses inline sqlite3 backup fallback cleanly.
    no_cli_app = tmp_path / "app_without_state_cli"
    no_cli_app.mkdir()
    fallback_backups = tmp_path / "backups_no_cli"
    no_cli_env = _backup_env(db_path, fallback_backups, no_cli_app, max_count=4)
    no_cli_proc = _run_backup_cli(bash_bin, script_path, no_cli_env, "backup")
    assert no_cli_proc.returncode == 0, no_cli_proc.stderr
    _assert_no_backup_orphans(fallback_backups, expected_snapshots=1)

    # 3. Unsupported scripts/state.py (lacking backup --db/--output) uses inline fallback cleanly.
    unsupported_app = tmp_path / "app_unsupported_state_cli"
    (unsupported_app / "scripts").mkdir(parents=True)
    (unsupported_app / "scripts" / "state.py").write_text(
        "import sys\nprint('utility without backup flags')\nsys.exit(2)\n",
        encoding="utf-8",
    )
    unsupported_backups = tmp_path / "backups_unsupported_cli"
    unsupported_env = _backup_env(db_path, unsupported_backups, unsupported_app, max_count=4)
    unsupported_proc = _run_backup_cli(bash_bin, script_path, unsupported_env, "backup")
    assert unsupported_proc.returncode == 0, unsupported_proc.stderr
    _assert_no_backup_orphans(unsupported_backups, expected_snapshots=1)

    # 4. Staged snapshot accompanied by a non-empty WAL is rejected and cleaned without promotion.
    split_wal_app = tmp_path / "app_split_wal_cli"
    (split_wal_app / "scripts").mkdir(parents=True)
    (split_wal_app / "scripts" / "state.py").write_text(
        "\n".join(
            [
                "import argparse, sqlite3",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "sub = parser.add_subparsers(dest='cmd', required=True)",
                "b = sub.add_parser('backup')",
                "b.add_argument('--db', required=True)",
                "b.add_argument('--output', required=True)",
                "args = parser.parse_args()",
                "src = sqlite3.connect(args.db, isolation_level=None)",
                "dst = sqlite3.connect(args.output, isolation_level=None)",
                "src.backup(dst); dst.close(); src.close()",
                "Path(f'{args.output}-wal').write_bytes(b'non-empty-wal-bytes')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    split_backups = tmp_path / "backups_split_wal"
    split_env = _backup_env(db_path, split_backups, split_wal_app, max_count=4)
    split_proc = _run_backup_cli(bash_bin, script_path, split_env, "backup")
    assert split_proc.returncode != 0
    assert "not self-contained" in split_proc.stderr
    assert list(split_backups.iterdir()) == []


def test_t_dep_04_repeated_wal_cycles_zero_orphans_and_readonly_verify(tmp_path: Path) -> None:
    """T-DEP-04: Repeated SQLiteStateStore WAL cycles leave zero orphans and support read-only verify."""
    bash_bin, script_path = _prepare_backup_script(tmp_path)
    state_dir = tmp_path / "state"
    backup_dir = tmp_path / "backups"
    state_dir.mkdir()
    db_path = state_dir / "digital_mechanic.sqlite3"

    store, seeded_chat_ids = _seed_state_store(db_path, keep_open=True)
    assert store is not None
    env = _backup_env(db_path, backup_dir, REPO_ROOT, max_count=6)
    all_chat_ids = list(seeded_chat_ids)
    latest_snapshot: Path | None = None

    try:
        for cycle in range(1, 4):
            chat, _ = store.create_chat_session()
            all_chat_ids.append(chat.chat_id)
            store.append_message(
                chat.chat_id,
                ChatMessage(
                    message_id=0,
                    chat_id=chat.chat_id,
                    context_version=chat.context_version,
                    role="user",
                    content=f"Цикл проверки WAL #{cycle}",
                    correlation_id=f"corr-cycle-{cycle}",
                    created_at=f"2026-11-27T10:1{cycle}:00Z",
                ),
            )
            wal_file = Path(f"{db_path}-wal")
            assert wal_file.is_file() and wal_file.stat().st_size > 0

            time.sleep(0.05)
            backup_proc = _run_backup_cli(bash_bin, script_path, env, "backup")
            assert backup_proc.returncode == 0, f"cycle {cycle} backup failed:\n{backup_proc.stderr}"
            snapshots = _assert_no_backup_orphans(backup_dir, expected_snapshots=cycle)
            latest_snapshot = snapshots[-1]

            # Confirm snapshot preserves WAL header bytes [18:20] == [2, 2].
            assert latest_snapshot.read_bytes()[18:20] == b"\x02\x02"

            for _ in range(2):
                verify_proc = _run_backup_cli(bash_bin, script_path, env, "verify", latest_snapshot.as_posix())
                assert verify_proc.returncode == 0, verify_proc.stderr
                _assert_no_backup_orphans(backup_dir, expected_snapshots=cycle)
    finally:
        store.close_all()

    assert latest_snapshot is not None

    # Verify and restore directly from a read-only snapshot directory without creating sidecars.
    ro_dir = tmp_path / "readonly_snapshots"
    ro_dir.mkdir()
    ro_snap = ro_dir / latest_snapshot.name
    ro_sha = Path(f"{ro_snap}.sha256")
    shutil.copy2(latest_snapshot, ro_snap)
    shutil.copy2(Path(f"{latest_snapshot}.sha256"), ro_sha)
    ro_restore_dir = tmp_path / "restored_from_ro"
    ro_restore_target = ro_restore_dir / "digital_mechanic.sqlite3"

    ro_snap.chmod(stat.S_IREAD)
    ro_sha.chmod(stat.S_IREAD)
    if os.name != "nt":
        ro_dir.chmod(0o555)
    try:
        ro_verify = _run_backup_cli(bash_bin, script_path, env, "verify", ro_snap.as_posix())
        assert ro_verify.returncode == 0, ro_verify.stderr
        assert sorted(p.name for p in ro_dir.iterdir()) == sorted([ro_snap.name, ro_sha.name])

        ro_restore = _run_backup_cli(
            bash_bin,
            script_path,
            env,
            "restore",
            ro_snap.as_posix(),
            ro_restore_target.as_posix(),
        )
        assert ro_restore.returncode == 0, ro_restore.stderr
        assert sorted(p.name for p in ro_dir.iterdir()) == sorted([ro_snap.name, ro_sha.name])
        assert sorted(p.name for p in ro_restore_dir.iterdir()) == [ro_restore_target.name]
    finally:
        if os.name != "nt":
            ro_dir.chmod(0o755)
        ro_snap.chmod(stat.S_IREAD | stat.S_IWRITE)
        ro_sha.chmod(stat.S_IREAD | stat.S_IWRITE)

    # Corrupt active DB, restore twice in a row, verify zero sidecars/temps and full data recovery.
    db_path.write_bytes(b"corrupted-primary-database-bytes")
    for _ in range(2):
        restore_proc = _run_backup_cli(
            bash_bin,
            script_path,
            env,
            "restore",
            latest_snapshot.as_posix(),
            db_path.as_posix(),
        )
        assert restore_proc.returncode == 0, restore_proc.stderr
        assert sorted(p.name for p in state_dir.iterdir()) == [db_path.name]
        _assert_no_backup_orphans(backup_dir, expected_snapshots=3)

    # Failed restore from FK-corrupt snapshot must not clobber target DB or leave restore temp/sidecar files.
    fk_bad_snap = tmp_path / "fk_corrupt_snapshot.sqlite3"
    shutil.copy2(latest_snapshot, fk_bad_snap)
    fk_conn = sqlite3.connect(str(fk_bad_snap), isolation_level=None)
    try:
        fk_conn.execute("PRAGMA foreign_keys = OFF")
        fk_conn.execute(
            """
            INSERT INTO chat_messages (
                chat_id, context_version, role, content, correlation_id, created_at
            )
            VALUES ('ghost-chat', 1, 'user', 'bad fk', 'corr-bad', '2026-11-27T10:20:00Z')
            """
        )
    finally:
        fk_conn.close()
    for suffix in ("-wal", "-shm", "-journal"):
        Path(f"{fk_bad_snap}{suffix}").unlink(missing_ok=True)

    failed_restore = _run_backup_cli(bash_bin, script_path, env, "restore", fk_bad_snap.as_posix(), db_path.as_posix())
    assert failed_restore.returncode != 0
    assert sorted(p.name for p in state_dir.iterdir()) == [db_path.name]

    reopened = SQLiteStateStore(db_path)
    try:
        for cid in all_chat_ids:
            assert reopened.get_chat_session(cid) is not None
        assert len(all_chat_ids) == 5
    finally:
        reopened.close_all()


def test_t_dep_04_verify_nonempty_wal_and_invalid_checksum_handling(tmp_path: Path) -> None:
    """T-DEP-04: Verification reads non-empty WAL sidecars and fails closed cleanly on invalid checksums."""
    bash_bin, script_path = _prepare_backup_script(tmp_path)
    state_dir = tmp_path / "state"
    backup_dir = tmp_path / "backups"
    state_dir.mkdir()
    db_path = state_dir / "digital_mechanic.sqlite3"

    store, _ = _seed_state_store(db_path, keep_open=True)
    assert store is not None
    env = _backup_env(db_path, backup_dir, REPO_ROOT, max_count=4)
    try:
        backup_proc = _run_backup_cli(bash_bin, script_path, env, "backup")
        assert backup_proc.returncode == 0, backup_proc.stderr
        snap = _assert_no_backup_orphans(backup_dir, expected_snapshots=1)[0]

        # Inject an FK violation exclusively into the uncheckpointed live WAL.
        raw = sqlite3.connect(str(db_path), isolation_level=None)
        try:
            raw.execute("PRAGMA foreign_keys = OFF")
            raw.execute(
                """
                INSERT INTO chat_messages (
                    chat_id, context_version, role, content, correlation_id, created_at
                )
                VALUES ('uncheckpointed-ghost', 1, 'user', 'wal-only fk', 'corr-wal', '2026-11-27T10:30:00Z')
                """
            )
        finally:
            raw.close()

        wal_file = Path(f"{db_path}-wal")
        assert wal_file.is_file() and wal_file.stat().st_size > 0
        verify_live_wal = _run_backup_cli(bash_bin, script_path, env, "verify", db_path.as_posix())
        assert verify_live_wal.returncode != 0
        assert "foreign_key_check" in verify_live_wal.stderr
    finally:
        store.close_all()

    sha_file = Path(f"{snap}.sha256")
    restore_target = tmp_path / "tampered_restore_target.sqlite3"
    for bad_checksum_content in ("", "   \n", "not-hex-digest  snap.sqlite3\n", f"{'0' * 64}  {snap.name}\n"):
        sha_file.write_text(bad_checksum_content, encoding="utf-8")
        bad_verify = _run_backup_cli(bash_bin, script_path, env, "verify", snap.as_posix())
        assert bad_verify.returncode != 0
        assert "ERROR:" in bad_verify.stderr
        assert "Traceback" not in bad_verify.stderr
    bad_restore = _run_backup_cli(bash_bin, script_path, env, "restore", snap.as_posix(), restore_target.as_posix())
    assert bad_restore.returncode != 0
    assert not restore_target.exists()


def test_t_dep_04_prune_temp_remnants_preserves_active_db(tmp_path: Path) -> None:
    """T-DEP-04: Pruning cleans stale staging and restore remnants without deleting the active database."""
    bash_bin, script_path = _prepare_backup_script(tmp_path)
    shared_dir = tmp_path / "shared_state_and_backups"
    shared_dir.mkdir()
    db_path = shared_dir / "digital_mechanic.sqlite3"

    store, chat_ids = _seed_state_store(db_path, keep_open=True)
    assert store is not None
    try:
        remnants = [
            shared_dir / ".digital_mechanic_20260101T000000Z.sqlite3.tmp",
            shared_dir / ".digital_mechanic_20260101T000000Z.sqlite3.tmp-wal",
            shared_dir / ".digital_mechanic_20260101T000000Z.sqlite3.tmp-shm",
            shared_dir / ".digital_mechanic_20260101T000000Z.sqlite3.tmp.sha256",
            shared_dir / "..digital_mechanic_20260101T000000Z.sqlite3.tmp.deadbeef.tmp",
            shared_dir / "digital_mechanic.sqlite3.restore.tmp.99999",
            shared_dir / "digital_mechanic.sqlite3.restore.tmp.99999-shm",
            shared_dir / "digital_mechanic_20250101T000000Z.sqlite3.sha256",
        ]
        for remnant in remnants:
            remnant.write_bytes(b"stale-remnant")

        env = _backup_env(db_path, shared_dir, REPO_ROOT, max_count=2)
        backup_proc = _run_backup_cli(bash_bin, script_path, env, "backup")
        assert backup_proc.returncode == 0, backup_proc.stderr

        assert db_path.is_file()
        assert store.get_chat_session(chat_ids[0]) is not None
        assert store.get_chat_session(chat_ids[1]) is not None

        for remnant in remnants:
            assert not remnant.exists(), f"Stale remnant was not pruned: {remnant.name}"

        snapshots = sorted(shared_dir.glob("digital_mechanic_*.sqlite3"))
        assert len(snapshots) == 1
        snap = snapshots[0]
        assert Path(f"{snap}.sha256").is_file()
    finally:
        store.close_all()

    restore_dir = tmp_path / "restore_target_dir"
    restore_dir.mkdir()
    restored_db = restore_dir / "digital_mechanic.sqlite3"
    stale_restore_files = [
        restore_dir / "digital_mechanic.sqlite3.restore.tmp.77777",
        restore_dir / "digital_mechanic.sqlite3.restore.tmp.77777-wal",
        restore_dir / "digital_mechanic.sqlite3.restore.tmp.77777-shm",
    ]
    for stale in stale_restore_files:
        stale.write_bytes(b"stale-restore")

    restore_env = _backup_env(restored_db, shared_dir, REPO_ROOT, max_count=2)
    restore_proc = _run_backup_cli(
        bash_bin,
        script_path,
        restore_env,
        "restore",
        snap.as_posix(),
        restored_db.as_posix(),
    )
    assert restore_proc.returncode == 0, restore_proc.stderr
    assert sorted(p.name for p in restore_dir.iterdir()) == [restored_db.name]


def test_t_dep_03_customer_mock_healthcheck_fallback_probe() -> None:
    """T-DEP-03: Customer mock healthcheck succeeds on /health or /openapi.json fallback and rejects 503."""
    customer_cfg = _docker_compose_config_json((COMPOSE_BASE_PATH, COMPOSE_CUSTOMER_PATH))
    mock_test = customer_cfg["services"]["mock-ml"]["healthcheck"]["test"]
    assert isinstance(mock_test, list) and "-c" in mock_test
    mock_script = str(mock_test[mock_test.index("-c") + 1])
    assert "urllib.request.urlopen" in mock_script

    route_state = {"health": 404, "openapi": 200}

    class _MockHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(route_state["health"])
                self.end_headers()
            elif self.path == "/openapi.json":
                self.send_response(route_state["openapi"])
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    probe = mock_script.replace("127.0.0.1:8001", f"127.0.0.1:{port}")

    try:
        fallback_ok = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert fallback_ok.returncode == 0, fallback_ok.stderr

        route_state["health"] = 503
        fail_503 = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert fail_503.returncode != 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_t_dep_runtime_docker_daemon_available_check() -> None:
    """Runtime Docker check verifies active Linux daemon availability without pulling images or mutating state."""
    if not _docker_daemon_available():
        pytest.skip("Docker daemon is not running; runtime container build/up checks require an active Docker daemon")

    docker_bin = shutil.which("docker")
    assert docker_bin is not None
    proc = subprocess.run(
        [docker_bin, "info", "--format", "{{.OSType}}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=10,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip().lower() == "linux"
