"""Real headless Chromium browser tests for F1 voice capability, operator workflow, policy, and a11y.

Verification categories are explicitly separated and labeled:
- REAL_BROWSER_CAPABILITY_PROBE: Unmocked Chromium checks on real local HTTPS (TLS + Permissions-Policy),
  real non-secure LAN HTTP (window.isSecureContext === false), and localhost (voice disabled).
  Never fabricates physical microphone audio capture.
- EMULATED_SPEECH_RECOGNITION: Deterministic JS emulation of browser SpeechRecognition events
  verifying Russian consent, safe commands, blocked voice submit (0 TOiR POSTs), and error fallback.
- REAL_BROWSER_WORKFLOW_AND_A11Y: Real FastAPI + SQLite + BM25 + Verifier + Orchestrator loopback stack
  tested on Desktop (1280x900) and Mobile (360x800, touch) including official corpus cases when present.
"""

from __future__ import annotations

import datetime as dt
import http.server
import ipaddress
import json
import os
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from backend.api import create_app
from config.settings import Settings
from contracts.models import OFFICIAL_MANUAL_CITATIONS, TOIR_WIRE_ALLOWED_KEYS

REPO_ROOT = Path(__file__).resolve().parent.parent
UNNEGATED_DRIVE_RE = re.compile(
    r"(?<!\bне\s)\b(?:можно|разрешено|разрешается|допускается)\s+"
    r"(?:ехать|перегнать|перегонять|доехать|эксплуатировать|двигаться\s+своим\s+ходом)",
    re.IGNORECASE,
)


def _discover_chromium_exe() -> str | None:
    env_exe = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    if env_exe and Path(env_exe).is_file():
        return env_exe
    roots = [
        os.environ.get("PLAYWRIGHT_BROWSERS_PATH"),
        str(Path(os.environ["LOCALAPPDATA"]) / "ms-playwright") if os.environ.get("LOCALAPPDATA") else None,
        str(Path.home() / ".cache" / "ms-playwright"),
    ]
    found: list[Path] = []
    for root in roots:
        if not root or not Path(root).is_dir():
            continue
        for entry in Path(root).iterdir():
            if not entry.name.startswith("chromium"):
                continue
            for rel in (
                ("chrome-headless-shell-win64", "chrome-headless-shell.exe"),
                ("chrome-win64", "chrome.exe"),
                ("chrome-headless-shell-linux64", "chrome-headless-shell"),
                ("chrome-linux", "chrome"),
                ("chrome-linux64", "chrome"),
            ):
                cand = entry.joinpath(*rel)
                if cand.is_file():
                    found.append(cand)
    found.sort(reverse=True)
    return str(found[0]) if found else None


def _generate_ephemeral_tls_cert(tmp_dir: Path) -> tuple[Path, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "dm-lan.test")])
    now = dt.datetime.now(dt.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("dm-lan.test"),
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_dir / "localhost-test.crt"
    key_path = tmp_dir / "localhost-test.key"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


@contextmanager
def _start_loopback_workbench(
    tmp_path: Path,
    *,
    voice_enabled: bool = True,
    tls: bool = False,
    permissions_policy: str | None = None,
    min_ticket_confidence: float = 0.0,
    degraded_missing_index: bool = False,
    vehicles_path: Path | None = None,
) -> Iterator[dict[str, Any]]:
    v_path = vehicles_path or (REPO_ROOT / "fixtures" / "vehicles_fixture.json")
    raw_vehicles = json.loads(v_path.read_text(encoding="utf-8"))
    session_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for veh in raw_vehicles["vehicles"]:
        vid = veh["vehicle_id"]
        for sess in veh.get("sessions", []):
            session_lookup[(vid, sess["session_id"])] = {
                "vehicle_id": vid,
                "session_id": sess["session_id"],
                "status": sess["status"],
                "anomaly_type": sess.get("anomaly_type"),
                "anomaly_title": sess.get("anomaly_title"),
                "anomaly_score": sess.get("anomaly_score"),
                "confidence": sess.get("confidence"),
                "signal_quality": sess["signal_quality"],
                "description": sess["description"],
                "model_version": sess.get("model_version", "ux-test-v1"),
            }

    if vehicles_path is None:
        # Deterministic fixture cases covering <0.50 repeat-first, 0.56 warning ACK, and impossible pair.
        session_lookup[("SYN-001", "SYN-S-0001")] = {
            "vehicle_id": "SYN-001",
            "session_id": "SYN-S-0001",
            "status": "normal",
            "anomaly_type": None,
            "anomaly_title": None,
            "anomaly_score": 0.14,
            "confidence": 0.91,
            "signal_quality": "good",
            "description": "Штатная акустическая картина.",
            "model_version": "ux-test-v1",
        }
        session_lookup[("SYN-001", "SYN-S-0002")] = {
            "vehicle_id": "SYN-001",
            "session_id": "SYN-S-0002",
            "status": "anomaly",
            "anomaly_type": "F02",
            "anomaly_title": "Низкое давление масла",
            "anomaly_score": 0.74,
            "confidence": 0.48,
            "signal_quality": "warning",
            "description": "Низкая уверенность и помехи записи, признак снижения давления масла.",
            "model_version": "ux-test-v1",
        }
        session_lookup[("SYN-001", "SYN-S-0003")] = {
            "vehicle_id": "SYN-001",
            "session_id": "SYN-S-0003",
            "status": "anomaly",
            "anomaly_type": "F11",
            "anomaly_title": "Рециркуляция отработавших газов",
            "anomaly_score": 0.81,
            "confidence": 0.80,
            "signal_quality": "good",
            "description": "Неприменимый для ЯМЗ-236М2 код F11.",
            "model_version": "ux-test-v1",
        }

    state: dict[str, Any] = {"toir_requests": [], "toir_418": 0, "llm_calls": 0}
    lock = threading.Lock()

    class MockML(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            found = session_lookup.get((str(req.get("vehicle_id", "")), str(req.get("session_id", ""))))
            if found is None:
                body = json.dumps({"detail": "not found"}).encode("utf-8")
                self.send_response(404)
            else:
                body = json.dumps(found, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class MockTOiR(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(405)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            if not isinstance(req, dict) or set(req.keys()) != TOIR_WIRE_ALLOWED_KEYS:
                with lock:
                    state["toir_418"] += 1
                body = json.dumps({"detail": "invalid wire payload"}).encode("utf-8")
                self.send_response(418)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            refs = req.get("references") or []
            bad_refs = any(r.get("manual") not in OFFICIAL_MANUAL_CITATIONS for r in refs)
            if not req.get("operations") or not refs or bad_refs:
                body = json.dumps({"detail": "invalid operations or references"}).encode("utf-8")
                self.send_response(422)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            with lock:
                state["toir_requests"].append(req)
                tid = f"TKT-{len(state['toir_requests']):04d}"
            body = json.dumps({"ticket_id": tid, "status": "created"}).encode("utf-8")
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class MockLLM(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            with lock:
                state["llm_calls"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            tools = req.get("tools") or []
            tool_names = {t.get("function", {}).get("name") for t in tools if isinstance(t, dict)}
            user_text = "\n".join(str(m.get("content", "")) for m in req.get("messages", []) if m.get("role") == "user")
            has_search = "'tool': 'search_manual_evidence'" in user_text
            if tools and not has_search and "search_manual_evidence" in tool_names:
                choice_msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-rag",
                            "type": "function",
                            "function": {
                                "name": "search_manual_evidence",
                                "arguments": json.dumps(
                                    {"query": "давление масла проверка", "top_k": 4},
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                }
            elif tools:
                choice_msg = {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "answer_summary": (
                                "Наблюдение механика учтено; продолжите проверку узла "
                                "по руководству двигателя."
                            ),
                            "details": (
                                "Отсутствие прямого запрета не является разрешением "
                                "на движение своим ходом."
                            ),
                            "cited_chunk_ids": [],
                            "engineering_hypotheses": [],
                            "insufficient_evidence": False,
                        },
                        ensure_ascii=False,
                    ),
                }
            else:
                choice_msg = {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "summary": "По данным ML выявлено отклонение; требуется очная проверка по руководству.",
                            "engineering_hypotheses": ["Возможен износ или разрегулировка узла."],
                            "manual_checks": [],
                            "manual_repair_actions": [],
                            "cited_chunk_ids": [],
                            "limitations": ["Окончательный вывод подтверждается очной дефектовкой."],
                        },
                        ensure_ascii=False,
                    ),
                }
            body = json.dumps(
                {
                    "id": "ux-cmpl-1",
                    "object": "chat.completion",
                    "model": "ux-test-llm",
                    "choices": [{"index": 0, "message": choice_msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ml_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockML)
    toir_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockTOiR)
    llm_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockLLM)
    for srv in (ml_srv, toir_srv, llm_srv):
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        api_port = int(sock.getsockname()[1])

    settings = Settings(
        _env_file=None,
        dm_host="127.0.0.1",
        dm_port=api_port,
        dm_ml_api_url=f"http://127.0.0.1:{ml_srv.server_port}",
        dm_toir_api_url=f"http://127.0.0.1:{toir_srv.server_port}",
        dm_llm_base_url=f"http://127.0.0.1:{llm_srv.server_port}/v1",
        dm_llm_model="ux-test-llm",
        dm_vehicles_path=str(v_path),
        dm_fault_types_path=str(REPO_ROOT / "fixtures" / "fault_types.json"),
        dm_index_dir=str(tmp_path / "empty_index") if degraded_missing_index else str(REPO_ROOT / "fixtures" / "index"),
        dm_sqlite_path=str(tmp_path / "ux_browser.sqlite3"),
        dm_rate_limit_per_min=1000,
        dm_enable_voice_input=voice_enabled,
        dm_min_ticket_confidence=min_ticket_confidence,
    )
    app = create_app(settings=settings)
    if permissions_policy is not None:
        @app.middleware("http")
        async def _inject_permissions_policy(request: Any, call_next: Any) -> Any:
            resp = await call_next(request)
            resp.headers["Permissions-Policy"] = permissions_policy
            return resp

    uv_srv = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=api_port, log_level="warning", access_log=False)
    )
    uv_thread = threading.Thread(target=uv_srv.run, daemon=True)
    uv_thread.start()

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{api_port}/api/v1/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.05)

    tls_srv: http.server.ThreadingHTTPServer | None = None
    exposed_port = api_port
    scheme = "http"
    if tls:
        cert_path, key_path = _generate_ephemeral_tls_cert(tmp_path)
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        upstream_base = f"http://127.0.0.1:{api_port}"

        class _TlsReverseProxy(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _proxy(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else None
                fwd_headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in {"host", "connection", "content-length", "accept-encoding"}
                }
                req = urllib.request.Request(
                    f"{upstream_base}{self.path}",
                    data=body,
                    headers=fwd_headers,
                    method=self.command,
                )
                try:
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        status = resp.status
                        resp_headers = list(resp.headers.items())
                        resp_body = resp.read()
                except urllib.error.HTTPError as err:
                    status = err.code
                    resp_headers = list(err.headers.items())
                    resp_body = err.read()
                self.send_response(status)
                for hk, hv in resp_headers:
                    if hk.lower() in {"transfer-encoding", "connection", "content-length"}:
                        continue
                    self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(resp_body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(resp_body)
                self.close_connection = True

            do_GET = _proxy
            do_POST = _proxy
            do_PATCH = _proxy

        class _TlsHTTPServer(http.server.ThreadingHTTPServer):
            daemon_threads = True

            def process_request_thread(self, request: Any, client_address: Any) -> None:
                try:
                    request.settimeout(5.0)
                    tls_req = ssl_ctx.wrap_socket(request, server_side=True)
                except Exception:
                    try:
                        request.close()
                    except Exception:
                        pass
                    return
                super().process_request_thread(tls_req, client_address)

        tls_srv = _TlsHTTPServer(("127.0.0.1", 0), _TlsReverseProxy)
        threading.Thread(target=tls_srv.serve_forever, daemon=True).start()
        exposed_port = int(tls_srv.server_port)
        scheme = "https"

    try:
        yield {
            "port": exposed_port,
            "base_url": f"{scheme}://127.0.0.1:{exposed_port}",
            "state": state,
        }
    finally:
        if tls_srv is not None:
            tls_srv.shutdown()
            tls_srv.server_close()
        uv_srv.should_exit = True
        uv_thread.join(timeout=5.0)
        for srv in (ml_srv, toir_srv, llm_srv):
            srv.shutdown()
            srv.server_close()


def _launch_chromium(pw: Any) -> Any:
    exe = _discover_chromium_exe()
    kwargs: dict[str, Any] = {"headless": True, "args": ["--no-proxy-server"]}
    if exe:
        kwargs["executable_path"] = exe
    return pw.chromium.launch(**kwargs)


def _forward_lan_http_route(route: Any, base_url: str) -> None:
    req = route.request
    suffix = req.url.split("http://lan.example", 1)[1]
    target_url = f"{base_url}{suffix}"
    headers = {
        k: v
        for k, v in req.headers.items()
        if k.lower() not in {"host", "content-length", "connection"}
    }
    data = req.post_data_buffer
    http_req = urllib.request.Request(target_url, data=data, headers=headers, method=req.method)
    try:
        with urllib.request.urlopen(http_req, timeout=5) as resp:
            route.fulfill(status=resp.status, headers=dict(resp.headers.items()), body=resp.read())
    except urllib.error.HTTPError as err:
        route.fulfill(status=err.code, headers=dict(err.headers.items()), body=err.read())


def test_real_browser_microphone_capability_https_http_and_permissions_policy(tmp_path: Path) -> None:
    """REAL_BROWSER_CAPABILITY_PROBE (unmocked Chromium): HTTPS, non-secure HTTP, Permissions-Policy."""
    pw_sync = pytest.importorskip("playwright.sync_api")

    with pw_sync.sync_playwright() as pw:
        browser = _launch_chromium(pw)
        try:
            # 1. Real HTTPS with Caddyfile-equivalent Permissions-Policy: microphone=(self) on desktop & mobile 360px.
            with _start_loopback_workbench(
                tmp_path / "https_allow",
                voice_enabled=True,
                tls=True,
                permissions_policy="geolocation=(), camera=(), payment=(), microphone=(self)",
            ) as srv:
                viewports: tuple[tuple[str, dict[str, Any]], ...] = (
                    ("desktop", {"viewport": {"width": 1280, "height": 900}, "ignore_https_errors": True}),
                    (
                        "mobile_360",
                        {
                            "viewport": {"width": 360, "height": 800},
                            "is_mobile": True,
                            "has_touch": True,
                            "ignore_https_errors": True,
                        },
                    ),
                )
                for label, ctx_opts in viewports:
                    ctx = browser.new_context(**ctx_opts)
                    page = ctx.new_page()
                    page_errors: list[str] = []
                    page.on("pageerror", lambda err, errs=page_errors: errs.append(str(err)))
                    resp = page.goto(srv["base_url"], wait_until="networkidle")
                    assert resp is not None and resp.status == 200
                    assert "microphone=(self)" in (resp.headers.get("permissions-policy") or "")
                    page.wait_for_function("() => !document.getElementById('vehicle-select').disabled", timeout=10000)

                    probe = page.evaluate(
                        """async () => {
                          let permState = "unknown";
                          try {
                            const s = await navigator.permissions.query({ name: "microphone" });
                            permState = s.state;
                          } catch {}
                          const sr = window.SpeechRecognition || window.webkitSpeechRecognition;
                          return {
                            label: "REAL_BROWSER_CAPABILITY_PROBE",
                            protocol: location.protocol,
                            isSecureContext: window.isSecureContext,
                            hasSpeechRecognition: typeof sr === "function",
                            hasGetUserMedia: typeof navigator.mediaDevices?.getUserMedia === "function",
                            permState,
                            voiceBtnHidden: document.getElementById("btn-voice").hidden,
                          };
                        }"""
                    )
                    assert probe["protocol"] == "https:", f"{label}: expected https"
                    assert probe["isSecureContext"] is True, f"{label}: HTTPS must be secure context"
                    assert probe["hasSpeechRecognition"] is True, f"{label}: Chromium exposes webkitSpeechRecognition"
                    assert probe["hasGetUserMedia"] is True, f"{label}: HTTPS exposes mediaDevices.getUserMedia"
                    assert probe["permState"] in {"prompt", "granted", "denied"}
                    assert probe["voiceBtnHidden"] is False, f"{label}: #btn-voice should be visible on HTTPS"
                    assert page_errors == []
                    ctx.close()

            # 2. Real non-secure LAN HTTP (http://lan.example/): Chromium natively reports isSecureContext === false!
            with _start_loopback_workbench(tmp_path / "http_lan", voice_enabled=True, tls=False) as srv:
                ctx = browser.new_context(viewport={"width": 360, "height": 800}, is_mobile=True, has_touch=True)
                ctx.route("http://lan.example/**", lambda r, _req, u=srv["base_url"]: _forward_lan_http_route(r, u))
                page = ctx.new_page()
                page_errors = []
                page.on("pageerror", lambda err, errs=page_errors: errs.append(str(err)))
                page.goto("http://lan.example/", wait_until="networkidle")
                page.wait_for_function("() => !document.getElementById('vehicle-select').disabled", timeout=10000)
                http_probe = page.evaluate(
                    """() => ({
                      protocol: location.protocol,
                      isSecureContext: window.isSecureContext,
                      hasGetUserMedia: typeof navigator.mediaDevices?.getUserMedia === "function",
                      voiceBtnHidden: document.getElementById("btn-voice").hidden,
                    })"""
                )
                assert http_probe["protocol"] == "http:"
                assert http_probe["isSecureContext"] is False
                assert http_probe["hasGetUserMedia"] is False
                assert http_probe["voiceBtnHidden"] is False
                page.click("#btn-voice")
                panel_text = page.locator("#voice-panel").inner_text()
                assert "HTTPS" in panel_text
                assert page_errors == []
                ctx.close()

            # 3. Real HTTPS with Permissions-Policy: microphone=() blocks microphone policy cleanly.
            with _start_loopback_workbench(
                tmp_path / "https_blocked",
                voice_enabled=True,
                tls=True,
                permissions_policy="microphone=()",
            ) as srv:
                ctx = browser.new_context(viewport={"width": 1280, "height": 900}, ignore_https_errors=True)
                page = ctx.new_page()
                resp = page.goto(srv["base_url"], wait_until="networkidle")
                assert resp is not None and "microphone=()" in (resp.headers.get("permissions-policy") or "")
                page.wait_for_function("() => !document.getElementById('vehicle-select').disabled", timeout=10000)
                pol_allows = page.evaluate(
                    "() => (document.featurePolicy || document.permissionsPolicy)"
                    "?.allowsFeature?.('microphone') ?? null"
                )
                if pol_allows is False:
                    page.click("#btn-voice")
                    assert "Permissions-Policy" in page.locator("#voice-panel").inner_text()
                ctx.close()

            # 4. Feature flag DM_ENABLE_VOICE_INPUT=0 hides voice cleanly.
            with _start_loopback_workbench(tmp_path / "voice_off", voice_enabled=False, tls=False) as srv:
                ctx = browser.new_context(viewport={"width": 1280, "height": 900})
                page = ctx.new_page()
                page.goto(srv["base_url"], wait_until="networkidle")
                page.wait_for_function("() => !document.getElementById('vehicle-select').disabled", timeout=10000)
                assert page.eval_on_selector("#btn-voice", "el => el.hidden") is True
                ctx.close()
        finally:
            browser.close()


def test_emulated_voice_safety_operator_workflow_and_360px_desktop_a11y(tmp_path: Path) -> None:
    """EMULATED_SPEECH_RECOGNITION + real browser operator workflow, policy, observations, refusals & a11y."""
    pw_sync = pytest.importorskip("playwright.sync_api")

    emulated_voice_init = """
    window.__emulatedVoiceInstances = [];
    class EmulatedSpeechRecognition {
      constructor() {
        this.lang = "ru-RU";
        this.continuous = false;
        this.interimResults = true;
        this.maxAlternatives = 1;
        window.__emulatedVoiceInstances.push(this);
      }
      start() { this.onstart?.(); }
      abort() { this.onend?.(); }
      emitInterim(text) {
        this.onresult?.({ resultIndex: 0, results: [{ isFinal: false, 0: { transcript: text } }] });
      }
      emitFinal(text) {
        this.onresult?.({ resultIndex: 0, results: [{ isFinal: true, 0: { transcript: text } }] });
        this.onend?.();
      }
      emitError(code) {
        this.onerror?.({ error: code });
        this.onend?.();
      }
    }
    window.SpeechRecognition = EmulatedSpeechRecognition;
    window.webkitSpeechRecognition = EmulatedSpeechRecognition;
    """

    with _start_loopback_workbench(tmp_path / "workflow", voice_enabled=True, tls=False) as srv:
        with pw_sync.sync_playwright() as pw:
            browser = _launch_chromium(pw)
            try:
                # Mobile 360px + touch context for full end-to-end UX, voice safety, observations & a11y.
                ctx = browser.new_context(viewport={"width": 360, "height": 800}, is_mobile=True, has_touch=True)
                ctx.add_init_script(emulated_voice_init)
                page = ctx.new_page()
                page_errors: list[str] = []
                csp_violations: list[str] = []
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on(
                    "console",
                    lambda msg: csp_violations.append(msg.text)
                    if msg.type == "error" and "content security policy" in msg.text.lower()
                    else None,
                )

                page.goto(srv["base_url"], wait_until="networkidle")
                page.wait_for_function("() => !document.getElementById('vehicle-select').disabled", timeout=10000)

                # 1. Full confidence policy visible + expandable details.
                policy_chip = page.locator("#policy-chip").inner_text()
                assert "0.50" in policy_chip and "0.65" in policy_chip and "плохой сигнал" in policy_chip
                page.locator('[data-confidence-policy="full"] > summary').click()
                policy_full = page.locator('[data-confidence-policy="full"]').inner_text()
                assert "0.85" in policy_full and "не меняет срочность" in policy_full

                # 2. Select SYN-001 / SYN-S-0002 (conf 0.48, warning) and trigger diagnosis via EMULATED voice command.
                page.select_option("#vehicle-select", "SYN-001")
                page.wait_for_function(
                    "() => Array.from(document.getElementById('session-select').options)"
                    ".some(o => o.value === 'SYN-S-0002')",
                    timeout=10000,
                )
                page.select_option("#session-select", "SYN-S-0002")
                page.wait_for_function("() => !document.getElementById('btn-diagnose').disabled", timeout=5000)

                # Consent prompt decline -> Text fallback -> then accept -> safe voice command "Проверь запись".
                page.click("#btn-voice")
                page.locator('#voice-panel button:has-text("Текст")').click()
                assert page.locator("#voice-panel").is_hidden()

                page.click("#btn-voice")
                page.locator('#voice-panel button:has-text("Продолжить")').click()
                with page.expect_response(lambda r: "/diagnose" in r.url and r.request.method == "POST"):
                    page.evaluate("() => window.__emulatedVoiceInstances.at(-1).emitFinal('Проверь запись')")

                # 3. Short Russian verdict + no raw English signal enum + <0.50 warning + tech details.
                page.wait_for_selector("#verdict-card .badge-anomaly", timeout=5000)
                verdict_text = page.locator("#verdict-card").inner_text()
                assert "Сигнал: предупреждение" in verdict_text
                assert "Сигнал: warning" not in verdict_text
                assert "0.50" in verdict_text and "0.65" in verdict_text
                assert not UNNEGATED_DRIVE_RE.search(verdict_text)

                page.locator('[data-technical-details="verdict"] > summary').click()
                assert "ux-test-v1" in page.locator('[data-technical-details="verdict"]').inner_text()

                # 4. Blocked voice submit MUST NEVER submit a ticket and MUST display Russian refusal after onend.
                page.click("#btn-voice")
                page.evaluate(
                    "() => window.__emulatedVoiceInstances.at(-1)"
                    ".emitFinal('Подтверди и отправь заявку в ТОиР')"
                )
                assert page.locator("#voice-panel").is_visible()
                assert "голосом запрещены" in page.locator("#voice-panel").inner_text().lower()
                assert len(srv["state"]["toir_requests"]) == 0

                # 5. Emulated voice dictation + IME Enter guard (isComposing=true MUST NOT submit message).
                page.click("#btn-voice")
                page.evaluate(
                    "() => window.__emulatedVoiceInstances.at(-1)"
                    ".emitFinal('Какое давление масла по норме?')"
                )
                assert "Какое давление масла по норме?" in page.input_value("#chat-input")
                user_msgs_before = page.locator("#chat-timeline .msg-user").count()
                page.evaluate(
                    """() => {
                      const el = document.getElementById("chat-input");
                      const ev = new KeyboardEvent("keydown", {
                        key: "Enter", isComposing: true, bubbles: true, cancelable: true,
                      });
                      el.dispatchEvent(ev);
                    }"""
                )
                assert page.locator("#chat-timeline .msg-user").count() == user_msgs_before

                # 6. Actionable step checks + observation capture (marks_matched -> confirmed -> chat & draft).
                step_cbs = page.locator('#chat-timeline [data-section="manual_checks"] input[type="checkbox"]')
                assert step_cbs.count() >= 1
                step_cbs.first.check()
                page.locator('[data-obs-outcome="marks_matched"]').click()
                assert page.locator('[data-non-clearance-notice="true"]').is_visible()
                page.locator('[data-obs-outcome="confirmed"]').click()
                page.fill("#mechanic-observation-input", "При осмотре выявлено падение давления масла")
                with page.expect_response(lambda r: "/messages" in r.url and r.request.method == "POST"):
                    page.click("#btn-send-observation")
                assert "Дефект подтверждён осмотром" in page.locator("#chat-timeline").inner_text()
                assert len(srv["state"]["toir_requests"]) == 0

                # Coordinate observation into draft (requires Save + ACK + Confirm, never auto-submits!).
                with page.expect_response(lambda r: "/ticket-drafts" in r.url and r.request.method == "POST"):
                    page.click("#btn-observation-to-draft")
                page.wait_for_selector("#ticket-drawer:not([hidden]) #draft-conclusion", timeout=5000)
                assert "падение давления масла" in page.input_value("#draft-conclusion")
                assert page.locator('#ticket-drawer [data-repeat-first="true"]').is_visible()
                assert page.eval_on_selector("#btn-confirm-ticket", "el => el.disabled") is True
                assert len(srv["state"]["toir_requests"]) == 0

                # Mobile 360px overflow & tap target checks with open drawer + nested manual drawer focus restoration.
                drawer_layout = page.evaluate(
                    """() => ({
                      scrollWidth: document.documentElement.scrollWidth,
                      bgInert: document.querySelector("main").inert === true,
                    })"""
                )
                assert drawer_layout["scrollWidth"] <= 360
                assert drawer_layout["bgInert"] is True

                with page.expect_response(lambda r: "/api/v1/manuals/" in r.url and r.request.method == "GET"):
                    page.locator("#ticket-drawer .citation-pill").first.click()
                page.wait_for_selector("#manual-drawer:not([hidden]) .manual-excerpt", timeout=5000)
                assert "Текст PDF" in page.locator("#manual-drawer").inner_text()
                page.keyboard.press("Escape")
                page.wait_for_selector("#manual-drawer", state="hidden", timeout=5000)
                assert page.locator("#ticket-drawer").is_visible()

                # Save modified conclusion -> ACK -> explicit confirm (201, exact 8 keys).
                with page.expect_response(
                    lambda r: "/ticket-drafts/" in r.url and r.request.method == "PATCH"
                ) as patch_info:
                    page.locator('#ticket-drawer button:has-text("Сохранить изменения")').click()
                assert patch_info.value.status == 200, (
                    f"PATCH failed ({patch_info.value.status}): {patch_info.value.text()}"
                )
                page.check("#ticket-ack-checkbox")
                page.wait_for_function("() => !document.getElementById('btn-confirm-ticket').disabled", timeout=5000)
                with page.expect_response(lambda r: "/confirm" in r.url and r.request.method == "POST") as conf_info:
                    page.click("#btn-confirm-ticket")
                assert conf_info.value.status == 201
                assert len(srv["state"]["toir_requests"]) == 1
                assert set(srv["state"]["toir_requests"][0].keys()) == TOIR_WIRE_ALLOWED_KEYS
                page.keyboard.press("Escape")

                # 7. Switch to impossible pair SYN-001 / SYN-S-0003: observations reset + useful refusal + 0 TOiR POSTs.
                page.select_option("#session-select", "SYN-S-0003")
                page.wait_for_function("() => !document.getElementById('btn-diagnose').disabled", timeout=5000)
                with page.expect_response(lambda r: "/diagnose" in r.url and r.request.method == "POST"):
                    page.click("#btn-diagnose")
                gap_text = page.locator('[data-evidence-gap="PHYSICALLY_IMPOSSIBLE"]').first.inner_text()
                assert "конструкции" in gap_text.lower()
                assert "вне системы" in gap_text.lower() or "вне продукта" in gap_text.lower()
                assert len(srv["state"]["toir_requests"]) == 1

                # 8. Mobile 360px full accessibility, headings, labels, font-size, and tap-target audit.
                a11y = page.evaluate(
                    """() => {
                      const headings = [...document.querySelectorAll("h1,h2,h3,h4,h5,h6")]
                        .filter(h => !h.closest("[hidden]"))
                        .map(h => Number(h.tagName[1]));
                      let skippedHeading = false;
                      for (let i = 1; i < headings.length; i += 1) {
                        if (headings[i] > headings[i - 1] + 1) skippedHeading = true;
                      }
                      const headingInSummary = document.querySelectorAll(
                        "summary h1, summary h2, summary h3, summary h4"
                      ).length;
                      const controls = [...document.querySelectorAll("input,select,textarea")]
                        .filter(n => !n.closest("[hidden]"));
                      const unlabeled = controls.filter(n => {
                        const hasFor = Boolean(n.id && document.querySelector(`label[for="${n.id}"]`));
                        return !hasFor && !n.getAttribute("aria-label") && !n.closest("label");
                      }).length;
                      const tapSel = "button,select,input[type='text'],textarea";
                      const tapViolations = [...document.querySelectorAll(tapSel)]
                        .filter(n => !n.hidden && !n.closest("[hidden]"))
                        .filter(n => {
                          const r = n.getBoundingClientRect();
                          return r.width > 0 && r.height > 0 && r.height < 44;
                        })
                        .map(n => ({ id: n.id, h: Math.round(n.getBoundingClientRect().height) }));
                      const inputFontPx = parseFloat(getComputedStyle(document.getElementById("chat-input")).fontSize);
                      return {
                        scrollWidth: document.documentElement.scrollWidth,
                        h1Count: headings.filter(h => h === 1).length,
                        skippedHeading,
                        headingInSummary,
                        unlabeled,
                        tapViolations,
                        inputFontPx,
                      };
                    }"""
                )
                assert a11y["scrollWidth"] <= 360, f"360px overflow: {a11y}"
                assert a11y["h1Count"] == 1
                assert a11y["skippedHeading"] is False
                assert a11y["headingInSummary"] == 0
                assert a11y["unlabeled"] == 0
                assert a11y["tapViolations"] == [], f"Tap violations: {a11y['tapViolations']}"
                assert a11y["inputFontPx"] >= 16.0
                assert page_errors == []
                assert csp_violations == []
                ctx.close()

                # 9. Desktop 1280x900 keyboard skip-link + degraded missing-index status check.
                dctx = browser.new_context(viewport={"width": 1280, "height": 900})
                dpage = dctx.new_page()
                dpage.goto(srv["base_url"], wait_until="networkidle")
                dpage.wait_for_function("() => !document.getElementById('vehicle-select').disabled", timeout=10000)
                dpage.keyboard.press("Tab")
                assert dpage.evaluate("() => document.activeElement?.className") == "skip-link"
                dpage.keyboard.press("Enter")
                assert dpage.evaluate("() => document.activeElement?.id") == "chat-timeline"
                assert dpage.evaluate("() => document.documentElement.scrollWidth <= 1280") is True
                dctx.close()
                # 10. Non-misleading status when health reports degraded ML & missing index_version.
                deg_ctx = browser.new_context(viewport={"width": 1280, "height": 900})
                deg_page = deg_ctx.new_page()
                deg_page.route(
                    "**/api/v1/health",
                    lambda route: route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=json.dumps(
                            {
                                "status": "degraded",
                                "index_version": "",
                                "ml_ok": False,
                                "toir_ok": True,
                                "capabilities": {
                                    "history_enabled": False,
                                    "b3_fleet_enabled": False,
                                    "voice_enabled": False,
                                },
                                "confidence_policy": {
                                    "warning_threshold": 0.65,
                                    "repeat_first_threshold": 0.50,
                                    "min_ticket_confidence": 0.50,
                                    "min_ticket_confidence_enabled": True,
                                    "score_escalation_threshold": 0.85,
                                },
                            }
                        ),
                    ),
                )
                deg_page.goto(srv["base_url"], wait_until="networkidle")
                deg_page.wait_for_function(
                    "() => document.getElementById('service-status').textContent.includes('Индекс:')",
                    timeout=10000,
                )
                status_text = deg_page.locator("#service-status").inner_text()
                assert "ML: сбой" in status_text
                assert "Индекс: отсутствует" in status_text
                assert "заявка блокируется" in deg_page.locator("#policy-chip").inner_text()
                deg_ctx.close()
            finally:
                browser.close()


def _resolve_official_mock_zip() -> Path | None:
    env_zip = os.environ.get("DM_OFFICIAL_ARCHIVE_PATH")
    candidates = [
        Path(env_zip) if env_zip else None,
        Path(r"K:\AgentInfra\DM-Architecture-Freeze-20261126\customer\neurodvs_hackathon_mock_2026-11-16.zip"),
    ]
    for cand in candidates:
        if cand is not None and cand.is_file():
            return cand
    return None


def test_official_corpus_ui_cases_in_chromium(tmp_path: Path) -> None:
    """Read-only official 50-vehicle corpus UI cases (nullable model, 0.48, 0.56 warning, impossible F08, bad)."""
    pw_sync = pytest.importorskip("playwright.sync_api")
    official_zip = _resolve_official_mock_zip()
    if official_zip is None:
        pytest.skip("Official customer mock ZIP not present in environment")

    extracted_vehicles = tmp_path / "official_vehicles.json"
    with zipfile.ZipFile(official_zip) as zf:
        v_member = next((n for n in zf.namelist() if n.endswith("vehicles.json")), None)
        assert v_member is not None, "vehicles.json not found inside official archive"
        extracted_vehicles.write_bytes(zf.read(v_member))

    with _start_loopback_workbench(
        tmp_path / "official_ui",
        voice_enabled=True,
        tls=False,
        vehicles_path=extracted_vehicles,
    ) as srv:
        with pw_sync.sync_playwright() as pw:
            browser = _launch_chromium(pw)
            try:
                ctx = browser.new_context(viewport={"width": 360, "height": 800}, is_mobile=True, has_touch=True)
                page = ctx.new_page()
                page_errors: list[str] = []
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.goto(srv["base_url"], wait_until="networkidle")
                page.wait_for_function(
                    "() => document.getElementById('vehicle-select').options.length === 50",
                    timeout=10000,
                )

                def _select_and_diagnose(vid: str, sid: str) -> str:
                    page.select_option("#vehicle-select", vid)
                    page.wait_for_function(
                        "(s) => Array.from(document.getElementById('session-select').options).some(o => o.value === s)",
                        arg=sid,
                        timeout=10000,
                    )
                    if page.input_value("#session-select") != sid:
                        page.select_option("#session-select", sid)
                    page.wait_for_function("() => !document.getElementById('btn-diagnose').disabled", timeout=5000)
                    with page.expect_response(lambda r: "/diagnose" in r.url and r.request.method == "POST"):
                        page.click("#btn-diagnose")
                    return page.locator("#verdict-card").inner_text()

                # 1. P227BB78 / S-0117: nullable МАЗ model + confidence 0.48 (< 0.50 repeat-first).
                v_048 = _select_and_diagnose("P227BB78", "S-0117")
                assert "null" not in page.locator("#meta-model").inner_text().lower()
                assert "0.50" in v_048 and "повторите запись" in v_048.lower()
                assert "0.48" in v_048

                # 2. C991PH47 / S-0148: ЗМЗ-5234.10 F12 warning (conf 0.56 >= 0.50, < 0.65).
                v_056 = _select_and_diagnose("C991PH47", "S-0148")
                assert "Сигнал: предупреждение" in v_056
                assert "Сигнал: warning" not in v_056
                assert "0.65" in v_056

                # 3. Y652CK98 / S-0132: ЗМЗ-5234.10 petrol + diesel F08 -> PHYSICALLY_IMPOSSIBLE refusal.
                v_imp = _select_and_diagnose("Y652CK98", "S-0132")
                assert "Недостаточно данных" in v_imp
                gap_txt = page.locator('[data-evidence-gap="PHYSICALLY_IMPOSSIBLE"]').first.inner_text()
                assert "ЗМЗ-5234.10 РК" in gap_txt
                assert "вне системы" in gap_txt.lower() or "вне продукта" in gap_txt.lower()

                # 4. P456AT178 / S-0003: check_failed / bad -> hard stop, null as "—", never "0.00".
                v_bad = _select_and_diagnose("P456AT178", "S-0003")
                assert "Сбой записи" in v_bad
                assert "Сигнал: плохой" in v_bad
                assert "0.00" not in v_bad
                assert page.eval_on_selector("#btn-open-draft", "el => el.disabled") is True

                assert len(srv["state"]["toir_requests"]) == 0
                assert page.evaluate("() => document.documentElement.scrollWidth <= 360") is True
                assert page_errors == []
                ctx.close()
            finally:
                browser.close()
