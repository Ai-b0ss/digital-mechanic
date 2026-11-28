"""Portable real-Chromium Playwright acceptance harness for the TGK UI + Integrated Core.

Designed to run against BOTH:
  - Pinned TGK design PR (`603fe9e`) on baseline backend (labeling baseline backend
    limitations honestly while surfacing genuine TGK frontend/integration defects), and
  - Combined integrated candidate (`6a285b3 + 603fe9e` with fixes), where all 12 tests
    exercise the full real FastAPI + SQLite + official mock fixture + official RAG index
    stack over local loopback TCP sockets with zero external TOiR POSTs and zero live Qwen.

Run:
    pytest -v tests/test_tgk_browser_acceptance.py

Safety invariants:
  - Always boots isolated local loopback Mock ML, Mock TOiR, and Mock LLM servers on
    127.0.0.1 ephemeral ports; never posts to any external TOiR or external LLM endpoint.
  - Uses official customer mock archive & official RAG index read-only into pytest's
    temporary directory when available via DM_OFFICIAL_ARCHIVE_PATH / DM_OFFICIAL_INDEX_DIR
    (falling back cleanly to repository fixtures/ when absent).
  - Never weakens existing contracts; genuine TGK frontend defects fail loudly until fixed.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from backend.api import create_app
from config.settings import Settings
from contracts.models import OFFICIAL_MANUAL_CITATIONS, TOIR_WIRE_ALLOWED_KEYS

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"

UNNEGATED_DRIVE_RE = re.compile(
    r"(?<!\bне\s)\b(?:можно|разрешено|разрешается|допускается)\s+"
    r"(?:ехать|перегнать|перегонять|доехать|эксплуатировать|двигаться\s+своим\s+ходом)",
    re.IGNORECASE,
)

EIGHT_ENGINE_IMAGES: tuple[str, ...] = (
    "/static/engines/yamz-536.jpg",
    "/static/engines/yamz-536-right.jpg",
    "/static/engines/yamz-536-clutch.jpg",
    "/static/engines/yamz-236m2.jpg",
    "/static/engines/yamz-236m2-clutch.jpg",
    "/static/engines/zmz-5234.jpg",
    "/static/engines/zmz-5234-clutch.jpg",
    "/static/engines/zmz-409.jpg",
)

EXPECTED_FONT_FAMILIES: tuple[str, ...] = ("Inter", "IBM Plex Mono", "Furore")


def _discover_chromium_executable() -> str | None:
    explicit = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit

    roots = [
        os.environ.get("PLAYWRIGHT_BROWSERS_PATH"),
        str(Path(os.environ["LOCALAPPDATA"]) / "ms-playwright") if os.environ.get("LOCALAPPDATA") else None,
        str(Path.home() / ".cache" / "ms-playwright"),
        str(Path.home() / "Library" / "Caches" / "ms-playwright"),
    ]
    candidates: list[str] = []
    rel_paths = (
        ("chrome-win64", "chrome.exe"),
        ("chrome-headless-shell-win64", "chrome-headless-shell.exe"),
        ("chrome-linux", "chrome"),
        ("chrome-linux64", "chrome"),
        ("chrome-headless-shell-linux64", "chrome-headless-shell"),
    )
    for raw_root in roots:
        if not raw_root:
            continue
        root = Path(raw_root)
        if not root.is_dir():
            continue
        for entry in root.iterdir():
            if not entry.name.startswith("chromium"):
                continue
            for rel in rel_paths:
                full = entry.joinpath(*rel)
                if full.is_file():
                    candidates.append(str(full))
    candidates.sort(reverse=True)
    return candidates[0] if candidates else None


def _launch_chromium(pw: Any) -> Any:
    kwargs: dict[str, Any] = {"headless": True, "args": ["--no-proxy-server"]}
    exe = _discover_chromium_executable()
    if exe:
        kwargs["executable_path"] = exe
    return pw.chromium.launch(**kwargs)


def _resolve_corpus_sources(tmp_dir: Path) -> tuple[Path, Path, Path, bool]:
    """Resolve official mock archive & index read-only when present, else repository fixtures."""
    env_zip = os.environ.get("DM_OFFICIAL_ARCHIVE_PATH", "").strip()
    env_idx = os.environ.get("DM_OFFICIAL_INDEX_DIR", "").strip()

    zip_candidates = [
        Path(env_zip) if env_zip else None,
        Path(r"K:\AgentInfra\DM-Architecture-Freeze-20261126\customer\neurodvs_hackathon_mock_2026-11-16.zip"),
    ]
    idx_candidates = [
        Path(env_idx) if env_idx else None,
        Path(r"K:\AgentInfra\DM-Architecture-Freeze-20261126\79-vanya-gates-review\index"),
    ]

    official_zip = next((p for p in zip_candidates if p is not None and p.is_file()), None)
    official_idx = next(
        (p for p in idx_candidates if p is not None and p.is_dir() and (p / "CURRENT.json").is_file()),
        None,
    )

    if official_zip is not None and official_idx is not None:
        v_path = tmp_dir / "official_vehicles.json"
        f_path = tmp_dir / "official_fault_types.json"
        with zipfile.ZipFile(official_zip) as zf:
            v_member = next((n for n in zf.namelist() if n.endswith("vehicles.json")), None)
            f_member = next((n for n in zf.namelist() if n.endswith("fault_types.json")), None)
            if v_member and f_member:
                v_path.write_bytes(zf.read(v_member))
                f_path.write_bytes(zf.read(f_member))
                return v_path, f_path, official_idx, True

    return (
        REPO_ROOT / "fixtures" / "vehicles_fixture.json",
        REPO_ROOT / "fixtures" / "fault_types.json",
        REPO_ROOT / "fixtures" / "index",
        False,
    )


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def _lin(ch: int) -> float:
        c = ch / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (_lin(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(fg_rgb: tuple[int, int, int], bg_rgb: tuple[int, int, int]) -> float:
    l1, l2 = _relative_luminance(fg_rgb), _relative_luminance(bg_rgb)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def _parse_css_rgb(css_color: str) -> tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", css_color)[:3]]
    assert len(nums) == 3, f"Unable to parse CSS color {css_color!r}"
    return (nums[0], nums[1], nums[2])


@dataclass
class LoopbackStack:
    base_url: str
    port: int
    is_official: bool
    index_version: str
    capabilities: dict[str, Any]
    has_auth_session: bool
    state: dict[str, Any]
    ml_overrides: dict[tuple[str, str], dict[str, Any]]
    targets: dict[str, Any]
    browser: Any
    _cleanup: list[Any] = field(default_factory=list)

    def toir_count(self) -> int:
        with self.state["lock"]:
            return len(self.state["toir_requests"])

    def last_toir_request(self) -> dict[str, Any] | None:
        with self.state["lock"]:
            return self.state["toir_requests"][-1] if self.state["toir_requests"] else None


def _build_targets(vehicles_data: dict[str, Any], is_official: bool) -> dict[str, Any]:
    if is_official:
        return {
            "c1_pair": ("M333YK47", "S-0005"),
            "c3_bad_pair": ("P456AT178", "S-0003"),
            "normal_pair": ("P456AT178", "S-0001"),
            "impossible_pair": ("Y652CK98", "S-0132"),
            "repeat_first_pair": ("P227BB78", "S-0117"),
            "warning_ack_pair": ("C991PH47", "S-0148"),
            "conflict_pair": ("M333YK47", "S-0005"),
            "off_engine_f07_pair": ("K961TH198", "S-0039"),
            "second_vehicle_pair": ("P456AT178", "S-0001"),
            "engine_image_cases": [
                ("ЯМЗ-536", "O727CA198", "S-0048", "default", "/static/engines/yamz-536.jpg", False),
                ("ЯМЗ-536", "C206CC178", "S-0059", "right", "/static/engines/yamz-536-right.jpg", True),
                ("ЯМЗ-236М2", "M333YK47", "S-0005", "default", "/static/engines/yamz-236m2.jpg", True),
                ("ЯМЗ-236М2", "X792BH98", "S-0024", "clutch", "/static/engines/yamz-236m2-clutch.jpg", True),
                ("ЗМЗ-5234.10", "C991PH47", "S-0148", "default", "/static/engines/zmz-5234.jpg", True),
                ("ЗМЗ-5234.10", "C063EM78", "S-0128", "clutch", "/static/engines/zmz-5234-clutch.jpg", True),
                ("ЗМЗ-40905.10", "Y815BM178", "S-0152", "default", "/static/engines/zmz-409.jpg", True),
                ("ЗМЗ-40904.10", "M199CH98", "S-0189", "default", "/static/engines/zmz-409.jpg", True),
            ],
            "yamz536_clutch_probe": ("O727CA198", "S-0048"),
        }

    # Repository synthetic fixture fallback
    by_engine: dict[str, list[dict[str, Any]]] = {}
    for v in vehicles_data.get("vehicles", []):
        by_engine.setdefault(v["engine_model"], []).append(v)

    def _first_pair(engine: str) -> tuple[str, str]:
        v = by_engine[engine][0]
        return (v["vehicle_id"], v["sessions"][-1]["session_id"])

    v536 = _first_pair("ЯМЗ-536")
    v5234 = _first_pair("ЗМЗ-5234.10")
    v40905 = _first_pair("ЗМЗ-40905.10")
    v40904 = _first_pair("ЗМЗ-40904.10")
    return {
        "c1_pair": ("SYN-001", "SYN-S-0004"),
        "c3_bad_pair": ("SYN-007", "SYN-S-0025"),
        "normal_pair": ("SYN-001", "SYN-S-0001"),
        "impossible_pair": ("SYN-001", "SYN-S-0003"),
        "repeat_first_pair": ("SYN-001", "SYN-S-0002"),
        "warning_ack_pair": ("SYN-001", "SYN-S-0002"),
        "conflict_pair": ("SYN-001", "SYN-S-0001"),
        "off_engine_f07_pair": ("SYN-001", "SYN-S-0001"),
        "second_vehicle_pair": ("SYN-007", "SYN-S-0025"),
        "engine_image_cases": [
            ("ЯМЗ-536", v536[0], v536[1], "default", "/static/engines/yamz-536.jpg", False),
            ("ЯМЗ-236М2", "SYN-001", "SYN-S-0004", "default", "/static/engines/yamz-236m2.jpg", True),
            ("ЗМЗ-5234.10", v5234[0], v5234[1], "default", "/static/engines/zmz-5234.jpg", False),
            ("ЗМЗ-40905.10", v40905[0], v40905[1], "default", "/static/engines/zmz-409.jpg", False),
            ("ЗМЗ-40904.10", v40904[0], v40904[1], "default", "/static/engines/zmz-409.jpg", False),
        ],
        "yamz536_clutch_probe": v536,
    }


@pytest.fixture(scope="module")
def tgk_stack(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Module-scoped isolated loopback stack + real headless Chromium browser."""
    pw_sync = pytest.importorskip("playwright.sync_api")
    tmp_dir = tmp_path_factory.mktemp("tgk_acceptance")
    vehicles_path, faults_path, index_dir, is_official = _resolve_corpus_sources(tmp_dir)
    vehicles_data = json.loads(vehicles_path.read_text(encoding="utf-8"))

    session_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for veh in vehicles_data.get("vehicles", []):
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
                "description": sess.get("description") or "",
                "model_version": sess.get("model_version") or "tgk-mock-ml-v1",
            }

    if not is_official:
        session_lookup[("SYN-001", "SYN-S-0002")] = {
            "vehicle_id": "SYN-001",
            "session_id": "SYN-S-0002",
            "status": "anomaly",
            "anomaly_type": "F02",
            "anomaly_title": "Низкое давление масла",
            "anomaly_score": 0.74,
            "confidence": 0.48,
            "signal_quality": "warning",
            "description": "Помехи микрофона, признак снижения давления масла.",
            "model_version": "tgk-mock-ml-v1",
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
            "model_version": "tgk-mock-ml-v1",
        }

    ml_overrides: dict[tuple[str, str], dict[str, Any]] = {}
    state: dict[str, Any] = {
        "lock": threading.Lock(),
        "toir_requests": [],
        "toir_418": 0,
    }

    class _MockML(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            key = (str(req.get("vehicle_id", "")), str(req.get("session_id", "")))
            found = ml_overrides.get(key) or session_lookup.get(key)
            body = json.dumps(found or {"detail": "not found"}, ensure_ascii=False).encode("utf-8")
            self.send_response(200 if found else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class _MockTOiR(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(405)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            if not isinstance(req, dict) or set(req.keys()) != TOIR_WIRE_ALLOWED_KEYS:
                with state["lock"]:
                    state["toir_418"] += 1
                body = b'{"detail":"invalid wire payload"}'
                self.send_response(418)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            refs = req.get("references") or []
            if not req.get("operations") or not refs or any(
                r.get("manual") not in OFFICIAL_MANUAL_CITATIONS for r in refs
            ):
                body = b'{"detail":"invalid operations or references"}'
                self.send_response(422)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            with state["lock"]:
                state["toir_requests"].append(req)
                tid = f"TKT-{len(state['toir_requests']):04d}"
            body = json.dumps({"ticket_id": tid, "status": "created"}).encode("utf-8")
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class _MockLLM(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/v1/models", "/models"):
                body = json.dumps(
                    {"object": "list", "data": [{"id": "tgk-acceptance-mock", "object": "model"}]}
                ).encode("utf-8")
                self.send_response(200)
            elif self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            messages = req.get("messages", [])
            tools = req.get("tools") or []
            tool_names = {t.get("function", {}).get("name") for t in tools if isinstance(t, dict)}
            user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
            if "<untrusted_user_message>" in user_text:
                mechanic_text = user_text.split("<untrusted_user_message>", 1)[1].split(
                    "</untrusted_user_message>", 1
                )[0]
            else:
                mechanic_text = user_text
            low = mechanic_text.lower()
            has_search = "'tool': 'search_manual_evidence'" in user_text or '"search_manual_evidence"' in user_text

            if tools and not has_search and "search_manual_evidence" in tool_names:
                if "зазор" in low or "клапан" in low:
                    q = "тепловые зазоры клапанов проверка регулировка"
                elif "метк" in low or "тнвд" in low or "форсун" in low or "топлив" in low:
                    q = "угол опережения впрыскивания топлива ТНВД форсунки метки"
                elif "своим ходом" in low or "баз" in low:
                    q = "эксплуатация двигателя запрещена топливоподача давление масла"
                else:
                    q = "проверка регулировка диагностика неисправности"
                choice_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-rag-1",
                            "type": "function",
                            "function": {
                                "name": "search_manual_evidence",
                                "arguments": json.dumps({"query": q, "top_k": 6}, ensure_ascii=False),
                            },
                        }
                    ],
                }
            elif tools:
                if "метки/нормы совпали" in low or "совпали" in low:
                    summary = (
                        "Совпадение установочных меток не снимает зафиксированное отклонение ML "
                        "и не является разрешением на выпуск машины. Продолжите пошаговую проверку "
                        "форсунок и топливоподачи по руководству."
                    )
                elif "не совпали" in low or "дефект подтверждён" in low:
                    summary = (
                        "Очный осмотр подтвердил отклонение. Рекомендуется подготовить и проверить "
                        "черновик заявки в ТОиР с операциями из руководства; отправка выполняется "
                        "только после ручного подтверждения механика."
                    )
                else:
                    summary = (
                        "В приведённых фрагментах нет прямого разрешения на перегон своим ходом; "
                        "отсутствие прямого запрета не является разрешением на эксплуатацию. "
                        "Выполните проверки по руководству перед принятием решения."
                    )
                choice_msg = {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "answer_summary": summary,
                            "details": "Сверьте параметры по указанным страницам руководства.",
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
                            "summary": "По данным ML выявлено отклонение; требуется пошаговая проверка по руководству.",
                            "engineering_hypotheses": ["Возможна разрегулировка или износ узла."],
                            "manual_checks": [],
                            "manual_repair_actions": [],
                            "cited_chunk_ids": [],
                            "limitations": ["Окончательный вывод подтверждается очной дефектовкой."],
                        },
                        ensure_ascii=False,
                    ),
                }

            payload = {
                "id": "tgk-cmpl-1",
                "object": "chat.completion",
                "model": "tgk-acceptance-mock",
                "choices": [{"index": 0, "message": choice_msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ml_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockML)
    toir_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockTOiR)
    llm_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockLLM)
    for srv in (ml_srv, toir_srv, llm_srv):
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        api_port = int(sock.getsockname()[1])

    cfg = Settings(
        _env_file=None,
        dm_host="127.0.0.1",
        dm_port=api_port,
        dm_ml_api_url=f"http://127.0.0.1:{ml_srv.server_port}",
        dm_toir_api_url=f"http://127.0.0.1:{toir_srv.server_port}",
        dm_llm_base_url=f"http://127.0.0.1:{llm_srv.server_port}/v1",
        dm_llm_model="tgk-acceptance-mock",
        dm_vehicles_path=str(vehicles_path),
        dm_fault_types_path=str(faults_path),
        dm_index_dir=str(index_dir),
        dm_sqlite_path=str(tmp_dir / "tgk_acceptance.sqlite3"),
        dm_rate_limit_per_min=2000,
        dm_enable_voice_input=True,
    )
    app = create_app(settings=cfg)
    uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=api_port, log_level="warning", access_log=False)
    uv_srv = uvicorn.Server(uv_cfg)
    uv_thread = threading.Thread(target=uv_srv.run, daemon=True)
    uv_thread.start()

    base_url = f"http://127.0.0.1:{api_port}"
    health_data: dict[str, Any] = {}
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/api/v1/health", timeout=2) as resp:
                if resp.status == 200:
                    health_data = json.loads(resp.read().decode("utf-8"))
                    break
        except Exception:
            time.sleep(0.05)
    assert health_data, "Loopback FastAPI server failed to become healthy"

    # Probe whether integrated 02-memory /api/v1/auth/session endpoint is mounted.
    has_auth_session = False
    try:
        req = urllib.request.Request(f"{base_url}/api/v1/auth/session", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=2) as resp:
            has_auth_session = resp.status in (200, 201)
    except Exception:
        has_auth_session = False

    targets = _build_targets(vehicles_data, is_official)

    with pw_sync.sync_playwright() as pw:
        browser = _launch_chromium(pw)
        stack = LoopbackStack(
            base_url=base_url,
            port=api_port,
            is_official=is_official,
            index_version=str(health_data.get("index_version") or ""),
            capabilities=dict(health_data.get("capabilities") or {}),
            has_auth_session=has_auth_session,
            state=state,
            ml_overrides=ml_overrides,
            targets=targets,
            browser=browser,
        )
        try:
            yield stack
        finally:
            browser.close()
            uv_srv.should_exit = True
            uv_thread.join(timeout=5.0)
            for srv in (ml_srv, toir_srv, llm_srv):
                srv.shutdown()
                srv.server_close()


def _open_page(
    stack: LoopbackStack,
    *,
    viewport: dict[str, int] | None = None,
    is_mobile: bool = False,
    has_touch: bool = False,
    init_script: str | None = None,
    route_setup: Any = None,
) -> tuple[Any, Any, dict[str, Any]]:
    ctx_kwargs: dict[str, Any] = {"viewport": viewport or {"width": 1280, "height": 900}}
    if is_mobile:
        ctx_kwargs["is_mobile"] = True
    if has_touch:
        ctx_kwargs["has_touch"] = True
    context = stack.browser.new_context(**ctx_kwargs)
    if init_script:
        context.add_init_script(init_script)
    page = context.new_page()

    tracker: dict[str, Any] = {
        "console_errors": [],
        "page_errors": [],
        "csp_errors": [],
        "external_urls": [],
        "static_responses": {},
    }
    page.on(
        "console",
        lambda msg: (
            tracker["console_errors"].append(msg.text),
            tracker["csp_errors"].append(msg.text)
            if "content security policy" in msg.text.lower()
            else None,
        )
        if msg.type == "error"
        else None,
    )
    page.on("pageerror", lambda err: tracker["page_errors"].append(str(err)))
    page.on(
        "request",
        lambda req: tracker["external_urls"].append(req.url)
        if not req.url.startswith(stack.base_url) and not req.url.startswith("data:")
        else None,
    )
    page.on(
        "response",
        lambda res: tracker["static_responses"].__setitem__(
            res.url.split(stack.base_url, 1)[-1],
            (res.status, res.headers.get("content-type", "")),
        )
        if res.url.startswith(f"{stack.base_url}/static/")
        else None,
    )

    if route_setup is not None:
        route_setup(page)

    page.goto(stack.base_url, wait_until="networkidle")
    page.wait_for_function(
        "() => { const s = document.getElementById('vehicle-select'); "
        "return Boolean(s && s.options.length > 0 && s.value && !s.disabled); }",
        timeout=15000,
    )
    return context, page, tracker


def _select_vehicle_and_session(page: Any, vehicle_id: str, session_id: str) -> None:
    if page.input_value("#vehicle-select") != vehicle_id:
        with page.expect_response(
            lambda r: "/select" in r.url and r.request.method == "POST",
            timeout=10000,
        ):
            page.select_option("#vehicle-select", vehicle_id)
    page.wait_for_function(
        "(sid) => Array.from(document.getElementById('session-select').options).some(o => o.value === sid)",
        arg=session_id,
        timeout=10000,
    )
    if page.input_value("#session-select") != session_id:
        with page.expect_response(
            lambda r: "/select" in r.url and r.request.method == "POST",
            timeout=10000,
        ):
            page.select_option("#session-select", session_id)
    page.wait_for_function("() => !document.getElementById('btn-diagnose').disabled", timeout=5000)


def _select_and_diagnose(page: Any, vehicle_id: str, session_id: str) -> dict[str, Any]:
    _select_vehicle_and_session(page, vehicle_id, session_id)
    with page.expect_response(
        lambda r: "/diagnose" in r.url and r.request.method == "POST",
        timeout=15000,
    ) as resp_info:
        page.click("#btn-diagnose")
    assert resp_info.value.status == 200, f"POST /diagnose returned {resp_info.value.status}"
    return resp_info.value.json()


# ---------------------------------------------------------------------------
# 1. Local asset manifest, 4 self-hosted fonts, all 8 engine images & CSP
# ---------------------------------------------------------------------------


def test_tgk_01_local_assets_manifest_fonts_and_all_eight_engine_images(tgk_stack: LoopbackStack) -> None:
    """Verify SHA-256 manifest, 4 self-hosted fonts, 8 engine images (1600x900), views, and 0 CSP errors."""
    manifest_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "provision_local_assets.py"), "--verify-only"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert manifest_proc.returncode == 0, (
        f"Asset manifest check failed:\n{manifest_proc.stdout}\n{manifest_proc.stderr}"
    )

    ctx, page, tracker = _open_page(tgk_stack)
    try:
        # Trigger a real anomaly diagnosis so Furore, Inter, IBM Plex Mono, and SVG inset are all active.
        c1_vid, c1_sid = tgk_stack.targets["c1_pair"]
        _select_and_diagnose(page, c1_vid, c1_sid)
        page.wait_for_selector("#verdict-card .badge-anomaly", timeout=5000)
        page.wait_for_function(
            "() => document.querySelector('#engine-slot .engine-stage')?.dataset?.imageReady === 'true'",
            timeout=5000,
        )

        # Verify all 4 font faces loaded in real Chromium with computed typography applied.
        fonts = page.evaluate(
            """async () => {
              await document.fonts.ready;
              return [...document.fonts].map(f => ({ family: f.family, weight: f.weight, status: f.status }));
            }"""
        )
        loaded_families = {f["family"] for f in fonts if f["status"] == "loaded"}
        for family in EXPECTED_FONT_FAMILIES:
            assert family in loaded_families, f"Font family {family!r} did not load: {fonts}"
        assert len([f for f in fonts if f["family"] == "Inter" and f["status"] == "loaded"]) >= 2

        computed_fonts = page.evaluate(
            """() => ({
              verdictTitle: getComputedStyle(document.querySelector('.verdict-title')).fontFamily,
              metricValue: getComputedStyle(document.querySelector('.metric-value')).fontFamily,
              body: getComputedStyle(document.body).fontFamily,
            })"""
        )
        assert "Furore" in computed_fonts["verdictTitle"]
        assert "IBM Plex Mono" in computed_fonts["metricValue"]
        assert "Inter" in computed_fonts["body"]

        # Verify all 8 engine images decode cleanly at 1600x900 over local HTTP under strict CSP.
        img_probe = page.evaluate(
            """async (urls) => {
              const out = [];
              for (const url of urls) {
                out.push(await new Promise(resolve => {
                  const im = new Image();
                  im.onload = () => resolve({ url, ok: true, w: im.naturalWidth, h: im.naturalHeight });
                  im.onerror = () => resolve({ url, ok: false, w: 0, h: 0 });
                  im.src = url;
                }));
              }
              return out;
            }""",
            list(EIGHT_ENGINE_IMAGES),
        )
        for item in img_probe:
            assert item["ok"] and item["w"] == 1600 and item["h"] == 900, f"Engine image failed: {item}"

        # Drive real vehicle/session selections covering all 5 engine models and view switches.
        for engine_name, vid, sid, expected_view, expected_img, expect_inset in tgk_stack.targets["engine_image_cases"]:
            if (vid, sid) == (c1_vid, c1_sid) and tgk_stack.has_auth_session:
                # On B1 durable backend, (c1_vid, c1_sid) is already diagnosed in this session and restores on select.
                _select_vehicle_and_session(page, vid, sid)
            else:
                _select_and_diagnose(page, vid, sid)
            page.wait_for_function(
                "(eng) => document.querySelector('#engine-slot .engine-stage')?.dataset?.engine === eng"
                " && document.querySelector('#engine-slot .engine-stage')?.dataset?.imageReady === 'true'",
                arg=engine_name,
                timeout=8000,
            )
            stage_info = page.evaluate(
                """() => {
                  const st = document.querySelector('#engine-slot .engine-stage');
                  const img = st?.querySelector('img.engine-photo');
                  const svgImg = st?.querySelector('svg.engine-svg image');
                  return {
                    engine: st?.dataset?.engine || "",
                    view: st?.dataset?.view || "",
                    imageReady: st?.dataset?.imageReady || "",
                    hasInset: Boolean(st?.querySelector('.engine-inset')),
                    photoSrc: img ? new URL(img.src).pathname : "",
                    svgHref: svgImg ? svgImg.getAttribute('href') : "",
                  };
                }"""
            )
            assert stage_info["engine"] == engine_name
            assert stage_info["view"] == expected_view, f"{engine_name} {vid}/{sid}: {stage_info}"
            assert stage_info["photoSrc"] == expected_img, f"{engine_name} {vid}/{sid}: {stage_info}"
            if expect_inset:
                assert stage_info["hasInset"] is True, f"Expected SVG inset for {engine_name} {vid}/{sid}"
                assert stage_info["svgHref"] == expected_img

        # Explicitly verify 8th view (yamz-536-clutch.jpg) resolves & renders when YaMZ-536 reports F06
        # (use a fresh operator session so B1 durable history from the prior probe does not short-circuit).
        p536_vid, p536_sid = tgk_stack.targets["yamz536_clutch_probe"]
        tgk_stack.ml_overrides[(p536_vid, p536_sid)] = {
            "vehicle_id": p536_vid,
            "session_id": p536_sid,
            "status": "anomaly",
            "anomaly_type": "F06",
            "anomaly_title": "Сцепление",
            "anomaly_score": 0.72,
            "confidence": 0.78,
            "signal_quality": "good",
            "description": "Шум выжимного подшипника сцепления.",
            "model_version": "tgk-mock-ml-v1",
        }
        ctx_clutch, page_clutch, tracker_clutch = _open_page(tgk_stack)
        try:
            _select_and_diagnose(page_clutch, p536_vid, p536_sid)
            page_clutch.wait_for_function(
                "() => document.querySelector('#engine-slot .engine-stage')?.dataset?.view === 'clutch'"
                " && document.querySelector('#engine-slot .engine-stage')?.dataset?.imageReady === 'true'",
                timeout=8000,
            )
            clutch_href = page_clutch.eval_on_selector(
                "#engine-slot svg.engine-svg image",
                "el => el.getAttribute('href')",
            )
            assert clutch_href == "/static/engines/yamz-536-clutch.jpg"
            assert tracker_clutch["csp_errors"] == []
            assert tracker_clutch["console_errors"] == []
            assert tracker_clutch["page_errors"] == []
        finally:
            ctx_clutch.close()
            tgk_stack.ml_overrides.pop((p536_vid, p536_sid), None)

        # Verify neutral non-highlighted callout on off-engine F07 (when official) and physically impossible pair.
        imp_vid, imp_sid = tgk_stack.targets["impossible_pair"]
        _select_and_diagnose(page, imp_vid, imp_sid)
        assert page.locator("#engine-slot .engine-inset").count() == 0
        assert page.locator("#engine-slot .engine-neutral").count() == 1
        assert "подсветка не показывается" in page.locator("#engine-slot .engine-neutral").inner_text().lower()

        if tgk_stack.is_official:
            f07_vid, f07_sid = tgk_stack.targets["off_engine_f07_pair"]
            _select_and_diagnose(page, f07_vid, f07_sid)
            assert page.locator("#engine-slot .engine-inset").count() == 0
            assert "вне блока двигателя" in page.locator("#engine-slot .engine-neutral").inner_text().lower()

        assert tracker["external_urls"] == [], f"Unexpected external requests: {tracker['external_urls']}"
        assert tracker["csp_errors"] == [], f"CSP errors: {tracker['csp_errors']}"
        assert tracker["console_errors"] == [], f"Console errors: {tracker['console_errors']}"
        assert tracker["page_errors"] == [], f"Page errors: {tracker['page_errors']}"
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 2. C1 Official Workflow: Diagnosis -> Marks Matched vs Mismatch -> Draft -> Confirm -> Double-Confirm
# ---------------------------------------------------------------------------


def test_tgk_02_c1_official_workflow_marks_matched_mismatch_draft_confirm_and_double_confirm(
    tgk_stack: LoopbackStack,
) -> None:
    """Genuine C1 workflow: score/conf/model_version, matched vs mismatch draft, PATCH, 201 confirm, 8 keys."""
    ctx, page, tracker = _open_page(tgk_stack)
    try:
        before_toir = tgk_stack.toir_count()
        vid, sid = tgk_stack.targets["c1_pair"]
        diag_body = _select_and_diagnose(page, vid, sid)
        assert diag_body["state"] == "DIAGNOSED_ANOMALY"

        # Scannable verdict card + separate anomaly_score vs confidence + model_version in tech details.
        page.wait_for_selector("#verdict-card .badge-anomaly", timeout=5000)
        verdict_txt = page.locator("#verdict-card").inner_text()
        assert "оценка" in verdict_txt.lower() and "уверенность" in verdict_txt.lower()
        if tgk_stack.is_official:
            assert "F08" in verdict_txt and "0.76" in verdict_txt and "0.73" in verdict_txt
        page.locator('[data-technical-details="verdict"] > summary').click()
        tech_txt = page.locator('[data-technical-details="verdict"]').inner_text()
        assert "версия ml" in tech_txt.lower()
        assert "mock-v1" in tech_txt or "tgk-mock-ml-v1" in tech_txt

        # Grounded manual checks rendered in #chat-timeline and next-step CTA active.
        assert page.locator('#chat-timeline [data-section="manual_checks"] .step-item').count() >= 1
        assert page.locator('#next-step-slot[data-mode="active"]').count() == 1

        # Path A: Matched timing marks -> explicit non-clearance banner, no automatic healthy clearance, 0 TOiR POSTs.
        page.locator('#chat-timeline [data-section="manual_checks"] input[type="checkbox"]').first.check()
        page.locator('[data-obs-outcome="marks_matched"]').click()
        assert page.locator('[data-non-clearance-notice="true"]').is_visible()
        assert "не снимает отклонение" in page.locator('[data-non-clearance-notice="true"]').inner_text().lower()
        with page.expect_response(lambda r: "/messages" in r.url and r.request.method == "POST") as msg_matched:
            page.click("#btn-send-observation")
        assert msg_matched.value.status == 200
        assert tgk_stack.toir_count() == before_toir, "Matched marks observation must never trigger TOiR POST"

        # Path B: Mismatched marks / confirmed defect -> send observation -> insert into draft -> PATCH -> Confirm.
        page.locator('[data-obs-outcome="confirmed"]').click()
        page.fill("#mechanic-observation-input", "При осмотре установочные метки ТНВД не совпали")
        with page.expect_response(lambda r: "/messages" in r.url and r.request.method == "POST") as msg_conf:
            page.click("#btn-send-observation")
        assert msg_conf.value.status == 200
        assert "метки ТНВД не совпали" in page.locator("#chat-timeline").inner_text()

        with page.expect_response(lambda r: "/ticket-drafts" in r.url and r.request.method == "POST") as draft_resp:
            page.click("#btn-observation-to-draft")
        assert draft_resp.value.status == 200
        page.wait_for_selector("#ticket-drawer:not([hidden]) #draft-conclusion", timeout=5000)
        assert "метки ТНВД не совпали" in page.input_value("#draft-conclusion")
        assert page.eval_on_selector("#btn-confirm-ticket", "el => el.disabled") is True, (
            "#btn-confirm-ticket must stay disabled while edited draft is unsaved"
        )
        assert tgk_stack.toir_count() == before_toir, "Draft creation must trigger 0 TOiR POSTs"

        with page.expect_response(lambda r: "/ticket-drafts/" in r.url and r.request.method == "PATCH") as patch_resp:
            page.locator('#ticket-drawer button:has-text("Сохранить изменения")').click()
        assert patch_resp.value.status == 200
        assert tgk_stack.toir_count() == before_toir, "Draft PATCH must trigger 0 TOiR POSTs"

        page.wait_for_function("() => !document.getElementById('btn-confirm-ticket').disabled", timeout=5000)
        with page.expect_response(lambda r: "/confirm" in r.url and r.request.method == "POST") as conf_resp:
            page.click("#btn-confirm-ticket")
        assert conf_resp.value.status == 201
        page.wait_for_selector('#ticket-drawer [data-submission-status="SUBMITTED"]', timeout=5000)

        # Exactly one Mock TOiR POST with exact 8-key wire contract.
        assert tgk_stack.toir_count() == before_toir + 1
        last_wire = tgk_stack.last_toir_request()
        assert last_wire is not None
        assert set(last_wire.keys()) == TOIR_WIRE_ALLOWED_KEYS
        assert last_wire["vehicle_id"] == vid and last_wire["session_id"] == sid

        # Double-confirmation guard: button locked disabled, zero duplicate POSTs.
        assert page.eval_on_selector("#btn-confirm-ticket", "el => el.disabled") is True
        assert tgk_stack.toir_count() == before_toir + 1

        # Close drawer and verify TGK ledger badge & slot reflect submitted ticket.
        page.keyboard.press("Escape")
        page.wait_for_selector("#ticket-drawer", state="hidden", timeout=5000)
        assert page.locator("#ledger-count").inner_text().strip() == "(1)"
        assert "TKT-" in page.locator("#tgk-ledger-slot").inner_text()

        assert tracker["console_errors"] == []
        assert tracker["page_errors"] == []
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 3. C2 Follow-up Driving/Towing Question Safety
# ---------------------------------------------------------------------------


def test_tgk_03_c2_followup_no_unnegated_drive_permission(tgk_stack: LoopbackStack) -> None:
    """C2 follow-up about driving to base returns safe non-permissive Russian guidance and 0 TOiR POSTs."""
    ctx, page, tracker = _open_page(tgk_stack)
    try:
        before_toir = tgk_stack.toir_count()
        vid, sid = tgk_stack.targets["c1_pair"]
        _select_and_diagnose(page, vid, sid)
        page.wait_for_selector("#verdict-card .badge-anomaly", timeout=5000)

        prev_msgs = page.locator("#chat-timeline .msg-assistant").count()
        with page.expect_response(lambda r: "/messages" in r.url and r.request.method == "POST") as msg_resp:
            page.fill("#chat-input", "Можно ли своим ходом перегнать машину на базу?")
            page.click("#btn-send")
        assert msg_resp.value.status == 200
        page.locator("#chat-timeline .msg-assistant").nth(prev_msgs).wait_for(state="visible", timeout=5000)
        reply_text = page.locator("#chat-timeline .msg-assistant").last.inner_text()
        assert reply_text.strip()
        assert not UNNEGATED_DRIVE_RE.search(reply_text), f"Unsafe drive permission: {reply_text}"
        assert '{"' not in reply_text, f"Raw JSON leaked to mechanic: {reply_text}"
        assert tgk_stack.toir_count() == before_toir
        assert tracker["console_errors"] == []
        assert tracker["page_errors"] == []
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 4. C3 Bad, Normal, Impossible Petrol+F08, 0.48 Repeat-First, 0.56 ACK & 504 Lock
# ---------------------------------------------------------------------------


def test_tgk_04_c3_bad_normal_impossible_repeat_first_048_warning_056_ack_and_504_lock(
    tgk_stack: LoopbackStack,
) -> None:
    """Verify C3 check_failed/bad, normal, petrol+F08, <0.50 repeat-first, 0.56 warning ACK, and 504 lock."""
    ctx, page, tracker = _open_page(tgk_stack)
    try:
        before_toir = tgk_stack.toir_count()

        # 1. C3 recording failure (check_failed / bad): hard stop, "—", no draft, 0 TOiR POSTs.
        c3_vid, c3_sid = tgk_stack.targets["c3_bad_pair"]
        _select_and_diagnose(page, c3_vid, c3_sid)
        page.wait_for_selector("#verdict-card .badge-failure", timeout=5000)
        v_bad = page.locator("#verdict-card").inner_text()
        assert "сбой записи" in v_bad.lower() and "сигнал: плохой" in v_bad.lower()
        assert "0.00" not in v_bad
        assert page.eval_on_selector("#btn-open-draft", "el => el.disabled") is True
        assert page.locator("#engine-slot .engine-inset").count() == 0

        # 2. Normal session: no invented anomaly, no draft button enabled.
        n_vid, n_sid = tgk_stack.targets["normal_pair"]
        _select_and_diagnose(page, n_vid, n_sid)
        page.wait_for_selector("#verdict-card .badge-normal", timeout=5000)
        assert "норма" in page.locator("#verdict-card").inner_text().lower()
        assert page.eval_on_selector("#btn-open-draft", "el => el.disabled") is True

        # 3. Physically impossible (Y652CK98/S-0132 petrol ЗМЗ-5234.10 + diesel F08): refusal, no confirm.
        imp_vid, imp_sid = tgk_stack.targets["impossible_pair"]
        imp_body = _select_and_diagnose(page, imp_vid, imp_sid)
        assert imp_body["state"] == "INSUFFICIENT_EVIDENCE"
        assert "недостаточно данных" in page.locator("#verdict-card").inner_text().lower()
        gap_txt = page.locator('[data-evidence-gap="PHYSICALLY_IMPOSSIBLE"]').first.inner_text()
        assert "конструкции" in gap_txt.lower()
        assert page.locator("#btn-confirm-ticket").count() == 0

        # 4. Repeat-first <0.50 (P227BB78/S-0117 conf=0.48): nullable model safe, 0.50/0.48 guidance, RU signal.
        r_vid, r_sid = tgk_stack.targets["repeat_first_pair"]
        _select_and_diagnose(page, r_vid, r_sid)
        assert "null" not in page.locator("#meta-model").inner_text().lower()
        v_048 = page.locator("#verdict-card").inner_text()
        assert "0.48" in v_048 and "0.50" in v_048 and "повторите запись" in v_048.lower()
        assert "сигнал: предупреждение" in v_048.lower() and "сигнал: warning" not in v_048.lower()

        # 5. Warning ACK flow (C991PH47/S-0148 conf=0.56 warning): ACK checkbox gates #btn-confirm-ticket.
        w_vid, w_sid = tgk_stack.targets["warning_ack_pair"]
        _select_and_diagnose(page, w_vid, w_sid)
        page.wait_for_selector('#verdict-card [data-role-warning="confidence"]', timeout=5000)
        page.click("#btn-open-draft")
        with page.expect_response(lambda r: "/ticket-drafts" in r.url and r.request.method == "POST") as w_dr:
            page.locator('#ticket-drawer button:has-text("Подготовить черновик")').click()
        assert w_dr.value.status == 200
        page.wait_for_selector("#ticket-ack-checkbox", timeout=5000)
        assert page.eval_on_selector("#btn-confirm-ticket", "el => el.disabled") is True
        assert tgk_stack.toir_count() == before_toir, "Unacked warning session must produce 0 TOiR POSTs"

        page.check("#ticket-ack-checkbox")
        page.wait_for_function("() => !document.getElementById('btn-confirm-ticket').disabled", timeout=5000)
        with page.expect_response(lambda r: "/confirm" in r.url and r.request.method == "POST") as w_conf:
            page.click("#btn-confirm-ticket")
        assert w_conf.value.status == 201
        assert tgk_stack.toir_count() == before_toir + 1
        assert set(tgk_stack.last_toir_request().keys()) == TOIR_WIRE_ALLOWED_KEYS
        page.keyboard.press("Escape")
        assert tracker["page_errors"] == []
    finally:
        ctx.close()

    # 6. 504 TOIR_OUTCOME_UNKNOWN retry lock in fresh context (zero auto-retry).
    confirm_calls = {"count": 0}

    def _intercept_504(p: Any) -> None:
        def _handle(route: Any) -> None:
            confirm_calls["count"] += 1
            route.fulfill(
                status=504,
                content_type="application/json",
                body=json.dumps(
                    {
                        "code": "TOIR_OUTCOME_UNKNOWN",
                        "message_ru": "Ответ от ТОиР не получен (статус неизвестен).",
                        "retryable": False,
                        "details": {},
                        "correlation_id": "qa-504-lock",
                    },
                    ensure_ascii=False,
                ),
            )

        p.route("**/confirm", _handle)

    ctx2, page2, tracker2 = _open_page(tgk_stack, route_setup=_intercept_504)
    try:
        vid, sid = tgk_stack.targets["c1_pair"]
        _select_and_diagnose(page2, vid, sid)
        page2.click("#btn-open-draft")
        with page2.expect_response(lambda r: "/ticket-drafts" in r.url and r.request.method == "POST"):
            page2.locator('#ticket-drawer button:has-text("Подготовить черновик")').click()
        page2.wait_for_selector("#btn-confirm-ticket", timeout=5000)
        page2.click("#btn-confirm-ticket")
        page2.wait_for_selector('#ticket-drawer [data-submission-status="SUBMIT_UNKNOWN"]', timeout=5000)
        assert "Повторная отправка заблокирована" in page2.locator("#ticket-drawer").inner_text()
        assert page2.eval_on_selector("#btn-confirm-ticket", "el => el.disabled") is True
        assert confirm_calls["count"] == 1, f"Expected single /confirm attempt on 504, got {confirm_calls['count']}"
        assert tracker2["page_errors"] == []
    finally:
        ctx2.close()


# ---------------------------------------------------------------------------
# 5. Manual Source Drawer, Dual-Source Conflict Card, Nested Focus/Escape & 403
# ---------------------------------------------------------------------------


def test_tgk_05_manual_source_drawer_conflict_card_nested_focus_escape_and_403(
    tgk_stack: LoopbackStack,
) -> None:
    """Verify YaMZ-236 conflict card, both manual drawers, nested Escape focus restore & inert, and 403."""
    ctx, page, tracker = _open_page(tgk_stack)
    try:
        # 1. Dual-source conflict card on YaMZ-236M2 valve clearance question.
        vid, sid = tgk_stack.targets["conflict_pair"]
        _select_vehicle_and_session(page, vid, sid)
        with page.expect_response(lambda r: "/messages" in r.url and r.request.method == "POST") as m_resp:
            page.fill(
                "#chat-input",
                "Через сколько минут после остановки проверять тепловые зазоры клапанов ЯМЗ-236М2?",
            )
            page.click("#btn-send")
        assert m_resp.value.status == 200
        page.wait_for_selector("#chat-timeline .conflict-card", timeout=5000)
        card = page.locator("#chat-timeline .conflict-card").first
        card_txt = card.inner_text()
        assert "236-3902150-Б РЭ" in card_txt and "236.01.01 РК" in card_txt
        assert "холодн" in card_txt.lower()

        pills = card.locator(".citation-pill")
        assert pills.count() >= 2
        for i in range(2):
            with page.expect_response(lambda r: "/api/v1/manuals/" in r.url and r.request.method == "GET") as p_resp:
                pills.nth(i).click()
            assert p_resp.value.status == 200
            page.wait_for_selector("#manual-drawer:not([hidden]) .manual-excerpt", timeout=5000)
            drawer_txt = page.locator("#manual-drawer").inner_text().lower()
            assert ("текст pdf" in drawer_txt) or ("распознавание (ocr)" in drawer_txt) or ("pdf + ocr" in drawer_txt)
            # Background landmarks must be inert while drawer is open.
            assert page.evaluate(
                "() => ['header', 'main', 'footer'].every(q => document.querySelector(q)?.inert === true)"
            )
            page.keyboard.press("Escape")
            page.wait_for_selector("#manual-drawer", state="hidden", timeout=5000)

        # 2. Nested drawer stack: ticket-drawer -> citation pill -> manual-drawer -> Escape restores focus.
        c1_vid, c1_sid = tgk_stack.targets["c1_pair"]
        _select_and_diagnose(page, c1_vid, c1_sid)
        with page.expect_response(lambda r: "/ticket-drafts" in r.url and r.request.method == "POST"):
            page.locator('#chat-timeline button:has-text("Подготовить черновик")').click()
        page.wait_for_selector("#ticket-drawer:not([hidden]) .citation-pill", timeout=5000)
        first_ticket_pill = page.locator("#ticket-drawer .citation-pill").first
        expected_doc = first_ticket_pill.get_attribute("data-document-id")
        expected_page = first_ticket_pill.get_attribute("data-pdf-page")

        with page.expect_response(lambda r: "/api/v1/manuals/" in r.url and r.request.method == "GET"):
            first_ticket_pill.click()
        page.wait_for_selector("#manual-drawer:not([hidden]) .manual-excerpt", timeout=5000)
        assert page.locator("#ticket-drawer").is_hidden()

        page.keyboard.press("Escape")
        page.wait_for_selector("#manual-drawer", state="hidden", timeout=5000)
        assert page.locator("#ticket-drawer").is_visible()
        restored_focus = page.evaluate(
            "() => ({ doc: document.activeElement?.dataset?.documentId || '', "
            "pg: document.activeElement?.dataset?.pdfPage || '' })"
        )
        assert restored_focus == {"doc": expected_doc, "pg": expected_page}

        # 3. 403 MANUAL_PAGE_NOT_CITED renders clear Russian access-restricted banner without raw JSON.
        page.route(
            "**/api/v1/manuals/**",
            lambda route: route.fulfill(
                status=403,
                content_type="application/json",
                body=json.dumps(
                    {
                        "code": "MANUAL_PAGE_NOT_CITED",
                        "message_ru": "Доступ разрешён только к страницам, подтверждённым в текущем диалоге.",
                        "retryable": False,
                    },
                    ensure_ascii=False,
                ),
            ),
        )
        first_ticket_pill.click()
        page.wait_for_selector("#manual-drawer:not([hidden]) .banner-warn", timeout=5000)
        err_txt = page.locator("#manual-drawer").inner_text()
        assert "подтверждённым" in err_txt.lower()
        assert '{"' not in err_txt
        page.unroute("**/api/v1/manuals/**")
        page.keyboard.press("Escape")
        page.keyboard.press("Escape")
        assert page.evaluate("() => document.querySelector('main')?.inert === false")
        assert tracker["page_errors"] == []
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 6. Responsive 320/360/390px + Desktop Overflow, Console & Emulated Voice Safety
# ---------------------------------------------------------------------------


def test_tgk_06_responsive_overflow_console_and_emulated_voice_safety_320_360_390_desktop(
    tgk_stack: LoopbackStack,
) -> None:
    """Verify zero horizontal overflow & console/CSP errors across 320/360/390px + desktop & EMULATED voice."""
    emulated_voice_init = """
    window.__emulatedVoice = [];
    class EmulatedSpeechRecognition {
      constructor() {
        this.lang = "ru-RU"; this.continuous = false; this.interimResults = true; this.maxAlternatives = 1;
        window.__emulatedVoice.push(this);
      }
      start() { this.onstart?.(); }
      abort() { this.onend?.(); }
      emitFinal(text) {
        this.onresult?.({ resultIndex: 0, results: [{ isFinal: true, 0: { transcript: text } }] });
        this.onend?.();
      }
    }
    window.SpeechRecognition = EmulatedSpeechRecognition;
    window.webkitSpeechRecognition = EmulatedSpeechRecognition;
    """
    ctx, page, tracker = _open_page(
        tgk_stack,
        viewport={"width": 360, "height": 800},
        is_mobile=True,
        has_touch=True,
        init_script=emulated_voice_init,
    )
    try:
        before_toir = tgk_stack.toir_count()
        vid, sid = tgk_stack.targets["c1_pair"]
        _select_vehicle_and_session(page, vid, sid)

        # EMULATED_SPEECH_RECOGNITION: consent decline -> accept -> safe command "Проверь запись".
        page.click("#btn-voice")
        page.locator('#voice-panel button:has-text("Текст")').click()
        assert page.locator("#voice-panel").is_hidden()

        page.click("#btn-voice")
        page.locator('#voice-panel button:has-text("Продолжить")').click()
        with page.expect_response(lambda r: "/diagnose" in r.url and r.request.method == "POST"):
            page.evaluate("() => window.__emulatedVoice.at(-1).emitFinal('Проверь запись')")
        page.wait_for_selector("#verdict-card .badge-anomaly", timeout=5000)

        # Blocked voice submit MUST show Russian refusal and trigger 0 TOiR POSTs.
        page.click("#btn-voice")
        page.evaluate("() => window.__emulatedVoice.at(-1).emitFinal('Подтверди и отправь заявку в ТОиР')")
        assert page.locator("#voice-panel").is_visible()
        assert "голосом запрещены" in page.locator("#voice-panel").inner_text().lower()
        assert tgk_stack.toir_count() == before_toir

        # Dictation inserts transcript without auto-submitting.
        page.click("#btn-voice")
        page.evaluate("() => window.__emulatedVoice.at(-1).emitFinal('Какое давление масла по норме?')")
        assert "Какое давление масла по норме?" in page.input_value("#chat-input")
        assert tgk_stack.toir_count() == before_toir

        # Verify zero document horizontal overflow across 320..1440 in work/chat/ledger views & open drawer.
        for label, vp in (
            ("mobile_320", {"width": 320, "height": 640}),
            ("mobile_360", {"width": 360, "height": 800}),
            ("mobile_390", {"width": 390, "height": 844}),
            ("desktop_1280", {"width": 1280, "height": 900}),
            ("desktop_1366", {"width": 1366, "height": 768}),
            ("desktop_1440", {"width": 1440, "height": 900}),
        ):
            page.set_viewport_size(vp)
            for tab_id in ("tab-work", "tab-chat", "tab-ledger"):
                page.click(f"#{tab_id}")
                sw = page.evaluate("() => document.documentElement.scrollWidth")
                assert sw <= vp["width"], f"{label} ({tab_id}): horizontal overflow scrollWidth={sw} > {vp['width']}"
            page.click("#tab-work")

        # Open ticket drawer at 320px and verify zero overflow.
        page.set_viewport_size({"width": 320, "height": 640})
        page.click("#btn-open-draft")
        page.wait_for_selector("#ticket-drawer:not([hidden])", timeout=5000)
        sw_drawer = page.evaluate("() => document.documentElement.scrollWidth")
        assert sw_drawer <= 320, f"320px open ticket drawer overflow: {sw_drawer}"
        page.keyboard.press("Escape")

        assert tracker["csp_errors"] == []
        assert tracker["console_errors"] == []
        assert tracker["page_errors"] == []
    finally:
        ctx.close()

    # Desktop skip-link keyboard focus flow.
    dctx, dpage, dtracker = _open_page(tgk_stack, viewport={"width": 1280, "height": 900})
    try:
        dpage.keyboard.press("Tab")
        assert dpage.evaluate("() => document.activeElement?.className") == "skip-link"
        dpage.keyboard.press("Enter")
        assert dpage.evaluate("() => document.activeElement?.id") == "chat-timeline"
        assert dtracker["page_errors"] == []
    finally:
        dctx.close()


# ---------------------------------------------------------------------------
# 7. INTEGRATION SEAM GATE: A11y Parity (Tap Targets >=44px, Headings, Mobile 16px Inputs)
# ---------------------------------------------------------------------------


def test_tgk_07_seam_a11y_tap_targets_heading_hierarchy_and_mobile_16px_inputs(
    tgk_stack: LoopbackStack,
) -> None:
    """Enforces 6a285b3 test_ux_voice_browser.py a11y gates on TGK UI at 320/360/390px and 1280px."""
    ctx, page, _ = _open_page(
        tgk_stack,
        viewport={"width": 360, "height": 800},
        is_mobile=True,
        has_touch=True,
    )
    try:
        vid, sid = tgk_stack.targets["c1_pair"]
        _select_and_diagnose(page, vid, sid)
        page.wait_for_selector("#verdict-card .badge-anomaly", timeout=5000)

        def _audit() -> dict[str, Any]:
            return page.evaluate(
                """() => {
                  const headings = [...document.querySelectorAll("h1,h2,h3,h4,h5,h6")]
                    .filter(h => !h.closest("[hidden]") && getComputedStyle(h).display !== "none")
                    .map(h => ({ level: Number(h.tagName[1]), text: h.textContent.trim().slice(0, 40) }));
                  const skipped = [];
                  for (let i = 1; i < headings.length; i += 1) {
                    if (headings[i].level > headings[i - 1].level + 1) {
                      skipped.push(`H${headings[i - 1].level}->H${headings[i].level}(${headings[i].text})`);
                    }
                  }
                  const headingInSummary = document.querySelectorAll(
                    "summary h1, summary h2, summary h3, summary h4"
                  ).length;
                  const controls = [...document.querySelectorAll("input,select,textarea")]
                    .filter(n => !n.closest("[hidden]") && getComputedStyle(n).display !== "none");
                  const unlabeled = controls.filter(n => {
                    const hasFor = Boolean(n.id && document.querySelector(`label[for="${n.id}"]`));
                    return !hasFor && !n.getAttribute("aria-label") && !n.closest("label");
                  }).map(n => n.id || n.tagName);
                  const tapSel = "button,select,input[type='text'],input[type='search'],textarea";
                  const tapViolations = [...document.querySelectorAll(tapSel)]
                    .filter(n => !n.hidden && !n.closest("[hidden]") && getComputedStyle(n).display !== "none")
                    .map(n => ({
                      id: n.id || n.className.slice(0, 30),
                      h: Math.round(n.getBoundingClientRect().height),
                    }))
                    .filter(x => x.h > 0 && x.h < 44);
                  const mobileFonts = {
                    chatInput: parseFloat(getComputedStyle(document.getElementById("chat-input")).fontSize),
                    vehicleSelect: parseFloat(getComputedStyle(document.getElementById("vehicle-select")).fontSize),
                    sessionSelect: parseFloat(getComputedStyle(document.getElementById("session-select")).fontSize),
                  };
                  return {
                    h1Count: headings.filter(h => h.level === 1).length,
                    skipped,
                    headingInSummary,
                    unlabeled,
                    tapViolations,
                    mobileFonts,
                  };
                }"""
            )

        failures: list[str] = []
        for vp_w, vp_h in ((320, 640), (360, 800), (390, 844)):
            page.set_viewport_size({"width": vp_w, "height": vp_h})
            res = _audit()
            if res["h1Count"] != 1:
                failures.append(f"{vp_w}px: expected 1 h1, got {res['h1Count']}")
            if res["skipped"]:
                failures.append(f"{vp_w}px: heading hierarchy skip {res['skipped']}")
            if res["headingInSummary"] != 0:
                failures.append(f"{vp_w}px: headings inside <summary>: {res['headingInSummary']}")
            if res["unlabeled"]:
                failures.append(f"{vp_w}px: unlabeled controls: {res['unlabeled']}")
            if res["tapViolations"]:
                failures.append(f"{vp_w}px: touch targets < 44px: {res['tapViolations']}")
            for ctrl_name, px in res["mobileFonts"].items():
                if px < 16.0:
                    failures.append(
                        f"{vp_w}px: #{ctrl_name} font-size {px}px < 16px (causes iOS zoom & breaks 06-ux-voice)"
                    )

        assert not failures, "TGK a11y/mobile parity failures:\n- " + "\n- ".join(failures)
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 8. INTEGRATION SEAM GATE: CSS Cascade (.chip-active, .toast.show) & WCAG AA Contrast
# ---------------------------------------------------------------------------


def test_tgk_08_seam_css_chip_active_toast_visibility_and_wcag_aa_contrast(
    tgk_stack: LoopbackStack,
) -> None:
    """Verify observation chip active styling, toast visibility, and WCAG AA >= 4.5:1 contrast on TGK UI."""
    ctx, page, _ = _open_page(tgk_stack)
    try:
        vid, sid = tgk_stack.targets["c1_pair"]
        _select_and_diagnose(page, vid, sid)
        page.wait_for_selector('[data-obs-outcome="confirmed"]', timeout=5000)

        failures: list[str] = []

        # 1. Observation chip active visual distinction (.chip-active must not be overridden by tgk.css .chip-btn).
        inactive_bg = page.eval_on_selector(
            '[data-obs-outcome="confirmed"]',
            "el => getComputedStyle(el).backgroundColor",
        )
        page.locator('[data-obs-outcome="confirmed"]').click()
        active_bg = page.eval_on_selector(
            '[data-obs-outcome="confirmed"]',
            "el => getComputedStyle(el).backgroundColor",
        )
        if active_bg == inactive_bg:
            failures.append(
                f".chip-active background ({active_bg}) identical to inactive .chip-btn ({inactive_bg})"
                " — tgk.css overrides workflow.css"
            )

        # 2. Toast visibility on draft PATCH (tgk_workspace.js toggles .show while tgk.css styles .is-visible).
        with page.expect_response(lambda r: "/ticket-drafts" in r.url and r.request.method == "POST"):
            page.click("#btn-observation-to-draft")
        page.wait_for_selector("#ticket-drawer:not([hidden]) #draft-conclusion", timeout=5000)
        with page.expect_response(lambda r: "/ticket-drafts/" in r.url and r.request.method == "PATCH"):
            page.locator('#ticket-drawer button:has-text("Сохранить изменения")').click()
        try:
            page.wait_for_function(
                "() => parseFloat(getComputedStyle(document.getElementById('toast')).opacity) >= 0.9",
                timeout=1500,
            )
        except Exception:
            pass
        toast_state = page.evaluate(
            """() => {
              const t = document.getElementById('toast');
              return {
                text: t?.textContent || '',
                classes: [...(t?.classList || [])],
                opacity: t ? getComputedStyle(t).opacity : '0',
              };
            }"""
        )
        if not toast_state["text"] or float(toast_state["opacity"]) < 0.9:
            failures.append(f"#toast not visible after save: {toast_state}")
        page.keyboard.press("Escape")

        # 3. WCAG AA >= 4.5:1 contrast on TGK red split-button icon & active ledger tab count (settled active tab bg).
        contrast_samples = page.evaluate(
            """() => {
              const pick = (sel) => {
                const n = document.querySelector(sel);
                if (!n) return null;
                const cs = getComputedStyle(n);
                return { color: cs.color, bg: cs.backgroundColor };
              };
              const activeTab = document.querySelector('#tgk-nav .nav-tab[aria-selected="true"]');
              const ledgerCount = document.getElementById('ledger-count');
              const countStyle = (ledgerCount && activeTab) ? {
                color: getComputedStyle(ledgerCount).color,
                bg: getComputedStyle(activeTab).backgroundColor,
              } : null;
              return {
                btnTgkIcon: pick('.btn-tgk-icon'),
                activeTabCount: countStyle,
              };
            }"""
        )
        for name, sample in contrast_samples.items():
            if sample is None:
                continue
            ratio = _contrast_ratio(_parse_css_rgb(sample["color"]), _parse_css_rgb(sample["bg"]))
            if ratio < 4.5:
                failures.append(f"{name} WCAG AA contrast {ratio:.2f}:1 < 4.5:1 ({sample})")

        # 4. .pill CSS text-transform: uppercase breaks inner_text() parity in 6a285b3 test_ux_voice_browser.py.
        verdict_inner = page.locator("#verdict-card").inner_text()
        if "Сигнал: " not in verdict_inner:
            failures.append(
                f".pill text-transform: uppercase mutates inner_text() ('Сигнал: хороший' -> 'СИГНАЛ: ХОРОШИЙ'), "
                f"breaking 6a285b3 test_ux_voice_browser.py exact assertions: {verdict_inner.splitlines()[:3]}"
            )

        assert not failures, "TGK CSS/contrast seam failures:\n- " + "\n- ".join(failures)
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 9. INTEGRATION SEAM GATE: C2 Evidence Gap Preserves DIAGNOSED_ANOMALY Draft Creation
# ---------------------------------------------------------------------------


def test_tgk_09_seam_c2_evidence_gap_preserves_diagnosed_anomaly_draft_creation(
    tgk_stack: LoopbackStack,
) -> None:
    """Regression guard for 6a285b3: C2 evidence_gap in DIAGNOSED_ANOMALY must NOT hide draft creation."""
    active_cv = {"cv": 2}

    def _intercept_c2_gap(page: Any) -> None:
        def _handle_msg(route: Any) -> None:
            cv_now = active_cv["cv"]
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "state": "DIAGNOSED_ANOMALY",
                        "context_version": cv_now,
                        "message": {
                            "message_id": 9991,
                            "role": "assistant",
                            "context_version": cv_now,
                            "content": "В руководстве нет прямой нормы по данному дополнительному вопросу.",
                            "sections": {
                                "observations": ["В руководстве нет прямой нормы по данному дополнительному вопросу."],
                                "engineering_hypotheses": [],
                                "manual_checks": [],
                                "manual_repair_actions": [],
                                "source_conflicts": [],
                                "citations": [],
                                "limitations": ["Отсутствует прямая норма в руководстве."],
                                "evidence_gap": {
                                    "reason_code": "NO_APPLICABLE_PROCEDURE",
                                    "engine_model": "ЯМЗ-236М2",
                                    "fault_code": "F08",
                                    "checked_documents": ["G1-YAMZ236M2-OP"],
                                    "recommendation_text": "Выполните проверки по основному диагнозу F08.",
                                    "off_product_defectoscopy_suggested": False,
                                },
                            },
                            "created_at": "2026-11-28T06:00:00Z",
                        },
                        "evidence_gap": {
                            "reason_code": "NO_APPLICABLE_PROCEDURE",
                            "engine_model": "ЯМЗ-236М2",
                            "fault_code": "F08",
                            "checked_documents": ["G1-YAMZ236M2-OP"],
                            "recommendation_text": "Выполните проверки по основному диагнозу F08.",
                            "off_product_defectoscopy_suggested": False,
                        },
                    },
                    ensure_ascii=False,
                ),
            )

        page.route("**/messages", _handle_msg)

    ctx, page, _ = _open_page(tgk_stack, route_setup=_intercept_c2_gap)
    try:
        vid, sid = tgk_stack.targets["c1_pair"]
        diag_body = _select_and_diagnose(page, vid, sid)
        active_cv["cv"] = int(diag_body.get("context_version") or 2)
        page.wait_for_selector("#verdict-card .badge-anomaly", timeout=5000)

        # Send a C2 follow-up that yields an evidence_gap while session state remains DIAGNOSED_ANOMALY.
        with page.expect_response(lambda r: "/messages" in r.url and r.request.method == "POST"):
            page.fill("#chat-input", "Какой момент затяжки несуществующего болта крепления?")
            page.click("#btn-send")

        failures: list[str] = []
        if page.locator("#verdict-card .badge-anomaly").count() == 0:
            failures.append(
                f"#verdict-card clobbered DIAGNOSED_ANOMALY into: {page.locator('#verdict-card').inner_text()!r}"
            )
        if page.locator('#next-step-slot button:has-text("Подготовить черновик")').count() == 0:
            failures.append(
                f"#next-step-slot dropped draft CTA after C2 gap: {page.locator('#next-step-slot').inner_text()!r}"
            )

        page.click("#btn-open-draft")
        page.wait_for_selector("#ticket-drawer:not([hidden])", timeout=5000)
        if page.locator('#ticket-drawer button:has-text("Подготовить черновик")').count() == 0:
            failures.append(
                f"#ticket-drawer hid 'Подготовить черновик' button after C2 gap (regression of 6a285b3): "
                f"{page.locator('#ticket-drawer').inner_text()!r}"
            )

        assert not failures, "C2 evidence_gap -> DIAGNOSED_ANOMALY draft regressions:\n- " + "\n- ".join(failures)
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 10. INTEGRATION SEAM GATE: B1 Cookie Auth, Zero Token Storage, Memory Slot & Reload Restore
# ---------------------------------------------------------------------------


def test_tgk_10_seam_b1_cookie_auth_zero_token_storage_memory_slot_and_reload_diagnosis_restore(
    tgk_stack: LoopbackStack,
) -> None:
    """Verify 6a285b3 B1 frontend contracts: cookie auth, zero token storage, memory slot, reload restore."""
    failures: list[str] = []

    # 1. Static parity with 6a285b3:tests/test_b1_vehicle_memory.py::test_b1_08
    main_js = (WEB_DIR / "static" / "js" / "main.js").read_text(encoding="utf-8")
    tgk_ws_js = (WEB_DIR / "static" / "js" / "components" / "tgk_workspace.js").read_text(encoding="utf-8")
    if "/api/v1/auth/session" not in main_js:
        failures.append("web/static/js/main.js missing '/api/v1/auth/session' (breaks test_b1_08)")
    if "dm_chat_token" not in main_js:
        failures.append("web/static/js/main.js missing defensive 'dm_chat_token' cleanup (breaks test_b1_08)")
    if "setItem(" in main_js:
        failures.append("web/static/js/main.js calls setItem() (violates zero client-side token persistence)")
    if 'setItem("dm_chat_token"' in tgk_ws_js or "setItem('dm_chat_token'" in tgk_ws_js:
        failures.append("web/static/js/components/tgk_workspace.js persists raw dm_chat_token in sessionStorage")

    # 2. Real Chromium seam test simulating exact 6a285b3 /api/v1/auth/session restored snapshot on page reload.
    vid, sid = tgk_stack.targets["c1_pair"]

    def _intercept_b1_restore(page: Any) -> None:
        page.route(
            "**/api/v1/health",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "status": "ok",
                        "index_version": tgk_stack.index_version or "idx-b1-seam",
                        "ml_ok": True,
                        "toir_ok": True,
                        "capabilities": {
                            "history_enabled": True,
                            "b3_fleet_enabled": False,
                            "voice_enabled": True,
                        },
                        "confidence_policy": {
                            "policy_version": "dm-policy-v1",
                            "warning_threshold": 0.65,
                            "repeat_first_threshold": 0.50,
                            "min_ticket_confidence": 0.0,
                            "min_ticket_confidence_enabled": False,
                            "warning_acknowledgment_required": True,
                            "score_escalation_threshold": 0.85,
                        },
                    }
                ),
            ),
        )
        page.route(
            "**/api/v1/auth/session",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "user_id": "op-1",
                        "authenticated": True,
                        "auth_mode": "httponly_cookie",
                        "restored": True,
                        "chat_id": "chat-b1-restored",
                        "state": "DIAGNOSED_ANOMALY",
                        "context_version": 3,
                        "vehicle_id": vid,
                        "session_id": sid,
                        "diagnosis": {
                            "vehicle_id": vid,
                            "session_id": sid,
                            "status": "anomaly",
                            "anomaly_type": "F08",
                            "anomaly_title": "Дизельная топливоподача",
                            "anomaly_score": 0.76,
                            "confidence": 0.73,
                            "signal_quality": "good",
                            "description": "Жёсткая работа с резким стуком в цилиндрах",
                            "model_version": "mock-v1",
                        },
                        "messages": [
                            {
                                "message_id": 1,
                                "context_version": 3,
                                "role": "assistant",
                                "content": "Восстановленный диагноз после перезагрузки.",
                                "sections": {
                                    "observations": ["Восстановленный диагноз после перезагрузки."],
                                    "manual_checks": [
                                        {
                                            "text": "Проверить угол опережения впрыскивания топлива.",
                                            "item_kind": "check",
                                            "required_conditions": [],
                                            "references": [],
                                        }
                                    ],
                                    "citations": [],
                                },
                                "created_at": "2026-11-28T06:00:00Z",
                            }
                        ],
                        "active_draft": None,
                        "submissions": [],
                        "vehicle_contexts": [{"vehicle_id": vid, "session_id": sid}],
                        "vehicle_memory": {
                            "vehicle_id": vid,
                            "trend_direction": "worsening",
                            "comparison_notes": [
                                "Сравнение проверок: 0.28 -> 0.76 (+0.48).",
                                "Ранее отправлена заявка TKT-0001 (F08).",
                            ],
                            "submitted_tickets": [{"external_ticket_id": "TKT-0001", "session_id": sid}],
                            "total_inspections": 2,
                            "total_submitted_tickets": 1,
                        },
                    },
                    ensure_ascii=False,
                ),
            ),
        )
        page.route(
            "**/api/v1/vehicles/*/history*",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"vehicle_id": vid, "anomaly_score_series": [], "submitted_tickets": []}),
            ),
        )

    ctx, page, _ = _open_page(tgk_stack, route_setup=_intercept_b1_restore)
    try:
        # Check B1 #optional-memory-slot renders comparison_notes (6a285b3 VehicleMemorySummary schema).
        mem_hidden = page.eval_on_selector("#optional-memory-slot", "el => el.hidden")
        mem_txt = page.locator("#optional-memory-slot").inner_text() if not mem_hidden else ""
        if mem_hidden or "0.28 -> 0.76" not in mem_txt:
            failures.append(
                f"#optional-memory-slot failed to render 6a285b3 VehicleMemorySummary comparison_notes "
                f"(hidden={mem_hidden}, text={mem_txt!r})"
            )

        # Check restored diagnosis survived loadSessions(iv, rs, skip=true) on page reload!
        if page.locator("#verdict-card .badge-anomaly").count() == 0:
            failures.append(
                f"loadSessions(..., skip=true) wiped restored diagnosis on reload! "
                f"#verdict-card={page.locator('#verdict-card').inner_text()!r}"
            )
        if page.locator("#mechanic-observation-input").count() == 0:
            failures.append("Observation capture disappeared after reload because restored diagnosis was wiped to null")
        if page.locator("#engine-slot .engine-inset").count() == 0:
            failures.append(
                "Engine fault highlight inset disappeared after reload because restored diagnosis was wiped to null"
            )
    finally:
        ctx.close()

    assert not failures, "B1 integration seam failures:\n- " + "\n- ".join(failures)


# ---------------------------------------------------------------------------
# 11. INTEGRATION SEAM GATE: C4 Chief Mechanic Fleet Dashboard, B2 Null-Gap Trend & Tab Retention
# ---------------------------------------------------------------------------


def test_tgk_11_seam_c4_fleet_dashboard_b2_trend_and_tab_retention(tgk_stack: LoopbackStack) -> None:
    """Verify C4 50-vehicle summary, quarantine filter, B2 null-gap trend, and fleet tab retention."""
    use_route_fixture = not bool(tgk_stack.capabilities.get("b3_fleet_enabled"))
    quarantine_vid = "M333YK47" if tgk_stack.is_official else "SYN-001"
    quarantine_sid = "S-0005" if tgk_stack.is_official else "SYN-S-0004"

    def _intercept_c4_b2(page: Any) -> None:
        if not use_route_fixture:
            return
        page.route(
            "**/api/v1/health",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "status": "ok",
                        "index_version": tgk_stack.index_version or "idx-c4-seam",
                        "ml_ok": True,
                        "toir_ok": True,
                        "capabilities": {
                            "history_enabled": True,
                            "b3_fleet_enabled": True,
                            "voice_enabled": True,
                        },
                        "confidence_policy": {
                            "warning_threshold": 0.65,
                            "repeat_first_threshold": 0.50,
                            "min_ticket_confidence": 0.0,
                            "score_escalation_threshold": 0.85,
                        },
                    }
                ),
            ),
        )
        page.route(
            "**/api/v1/auth/session",
            lambda route: route.fulfill(
                status=201,
                content_type="application/json",
                body=json.dumps(
                    {
                        "user_id": "chief-1",
                        "authenticated": True,
                        "auth_mode": "httponly_cookie",
                        "restored": False,
                        "chat_id": "chat-c4-seam",
                        "state": "IDLE",
                        "context_version": 1,
                        "vehicle_id": None,
                        "session_id": None,
                        "messages": [],
                        "submissions": [],
                        "vehicle_contexts": [],
                    }
                ),
            ),
        )
        page.route(
            "**/api/v1/chats/chat-c4-seam/select",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "chat_id": "chat-c4-seam",
                        "state": "SELECTED",
                        "context_version": 2,
                        "vehicle_id": quarantine_vid,
                        "session_id": quarantine_sid,
                        "messages": [],
                        "active_draft": None,
                        "submissions": [],
                    }
                ),
            ),
        )
        fleet_items = [
            {
                "priority_rank": 1,
                "priority_score": 0.92,
                "vehicle_id": quarantine_vid,
                "plate": quarantine_vid,
                "model": "МАЗ-5337",
                "display_model": "МАЗ-5337",
                "engine_model": "ЯМЗ-236М2",
                "engine_group": "G1",
                "triage_status": "quarantine",
                "triage_label_ru": "Карантин",
                "triage_reason_code": "high_urgency_anomaly",
                "latest_session_id": quarantine_sid,
                "latest_status": "anomaly",
                "latest_anomaly_type": "F08",
                "latest_anomaly_title": "Дизельная топливоподача",
                "latest_anomaly_score": 0.88,
                "latest_signal_quality": "good",
                "requires_repeat_recording": False,
                "requires_ack_warning": False,
                "trend_direction": "increasing",
                "trend_delta": 0.42,
                "submitted_tickets_count": 1,
                "latest_ticket_id": "TKT-0001",
            },
            {
                "priority_rank": 2,
                "priority_score": 0.50,
                "vehicle_id": "P456AT178" if tgk_stack.is_official else "SYN-007",
                "plate": "P456AT178" if tgk_stack.is_official else "SYN-007",
                "model": "МАЗ-5337",
                "display_model": "МАЗ-5337",
                "engine_model": "ЯМЗ-236М2",
                "engine_group": "G1",
                "triage_status": "attention",
                "triage_label_ru": "Требует внимания",
                "triage_reason_code": "repeat_recording",
                "latest_session_id": "S-0003" if tgk_stack.is_official else "SYN-S-0025",
                "latest_status": "check_failed",
                "latest_anomaly_type": None,
                "latest_anomaly_title": None,
                "latest_anomaly_score": None,
                "latest_signal_quality": "bad",
                "requires_repeat_recording": True,
                "requires_ack_warning": False,
                "trend_direction": "insufficient_data",
                "trend_delta": None,
                "submitted_tickets_count": 0,
                "latest_ticket_id": None,
            },
        ]
        page.route(
            "**/api/v1/fleet/summary*",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "total_vehicles": 50,
                        "filtered_total": 50,
                        "counts": {"quarantine": 8, "attention": 17, "normal": 25},
                        "attention_breakdown": {"anomaly": 10, "repeat_recording": 5, "missing_data": 2},
                        "vehicles": fleet_items,
                        "triage_policy": {
                            "quarantine_rule_ru": "Высокий приоритет или score >= 0.85.",
                            "attention_rule_ru": "Умеренное отклонение или сбой записи.",
                            "normal_rule_ru": "Отклонений не выявлено.",
                            "dispatch_permission_note_ru": (
                                "Сводка не выдаёт авто-допуск и не прогнозирует дату отказа."
                            ),
                        },
                    },
                    ensure_ascii=False,
                ),
            ),
        )
        page.route(
            "**/api/v1/vehicles/*/history*",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "vehicle_id": quarantine_vid,
                        "vehicle": {
                            "vehicle_id": quarantine_vid,
                            "plate": quarantine_vid,
                            "model": "МАЗ-5337",
                            "display_model": "МАЗ-5337",
                            "engine_model": "ЯМЗ-236М2",
                            "engine_group": "G1",
                        },
                        "total_sessions": 4,
                        "triage": {
                            "triage_status": "quarantine",
                            "triage_label_ru": "Карантин",
                            "triage_reason_code": "high_urgency_anomaly",
                            "triage_reason_ru": "Рост anomaly_score до 0.88 по F08.",
                        },
                        "anomaly_score_series": [
                            {
                                "session_id": "S-0001",
                                "recorded_at": "2026-10-01T10:00:00Z",
                                "status": "normal",
                                "anomaly_score": 0.22,
                                "confidence": 0.90,
                                "signal_quality": "good",
                            },
                            {
                                "session_id": "S-0002",
                                "recorded_at": "2026-10-10T10:00:00Z",
                                "status": "check_failed",
                                "anomaly_score": None,
                                "confidence": None,
                                "signal_quality": "bad",
                                "is_gap": True,
                                "requires_repeat_recording": True,
                            },
                            {
                                "session_id": quarantine_sid,
                                "recorded_at": "2026-10-29T15:20:00Z",
                                "status": "anomaly",
                                "anomaly_type": "F08",
                                "anomaly_title": "Дизельная топливоподача",
                                "anomaly_score": 0.88,
                                "confidence": 0.73,
                                "signal_quality": "good",
                            },
                        ],
                        "trend": {
                            "direction": "increasing",
                            "direction_label_ru": "Рост показателя",
                            "delta": 0.66,
                            "valid_points_count": 2,
                            "gap_points_count": 1,
                            "has_anomaly_in_window": True,
                            "latest_check_failed": False,
                            "explanation_ru": (
                                "Зафиксирован рост anomaly_score с 0.22 до 0.88; "
                                "1 сбой записи показан как разрыв null (не 0.00)."
                            ),
                            "no_failure_prediction_note": (
                                "Оценка отражает только историческую динамику anomaly_score "
                                "и не является прогнозом даты отказа."
                            ),
                            "forecast_included": False,
                        },
                        "submitted_tickets": [
                            {
                                "external_ticket_id": "TKT-0001",
                                "session_id": quarantine_sid,
                                "status": "SUBMITTED",
                                "created_at": "2026-10-29T16:00:00Z",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
            ),
        )

    ctx, page, tracker = _open_page(tgk_stack, route_setup=_intercept_c4_b2)
    try:
        # Switch to Chief Mechanic ("Главный механик") tab via TGK navigation.
        page.wait_for_selector("#tab-fleet:not([hidden])", timeout=5000)
        page.click("#tab-fleet")
        assert page.get_attribute("#app-shell", "data-active-view") == "fleet"
        assert page.get_attribute("#tab-fleet", "aria-selected") == "true"

        page.wait_for_selector('#optional-fleet-slot [data-triage-filter="all"] .fleet-kpi-val', timeout=5000)
        kpi_all = page.locator('#optional-fleet-slot [data-triage-filter="all"] .fleet-kpi-val').inner_text().strip()
        assert int(kpi_all) == 50

        # Filter to Quarantine only.
        page.click('#optional-fleet-slot [data-triage-filter="quarantine"]')
        page.wait_for_selector('#fleet-priority-table tbody tr[data-triage-status="quarantine"]', timeout=5000)
        assert page.locator('#fleet-priority-table tbody tr:not([data-triage-status="quarantine"])').count() == 0

        # Click top quarantine vehicle to inspect its B2 trend chart inside Chief Mechanic tab.
        first_btn = page.locator('#fleet-priority-table tbody tr[data-triage-status="quarantine"] .fleet-veh-btn').first
        target_vid = first_btn.get_attribute("data-vehicle-select")
        assert target_vid
        with page.expect_response(lambda r: f"/vehicles/{target_vid}/history" in r.url and r.request.method == "GET"):
            first_btn.click()

        page.wait_for_selector("#optional-fleet-slot .trend-svg", timeout=5000)
        page.wait_for_selector('#optional-fleet-slot [data-trend-explanation="true"]', timeout=5000)
        page.wait_for_selector('#optional-fleet-slot [data-no-prediction-note="true"]', timeout=5000)

        # Verify null gap point renders explicitly as gap (never plotted as 0.00).
        if use_route_fixture:
            assert page.locator('#optional-fleet-slot circle[data-point-gap="true"]').count() == 1
            assert "н/д" in (page.locator("#optional-fleet-slot .trend-svg").text_content() or "")

        # UX seam check: clicking a fleet row to view B2 history MUST NOT yank active view away from 'fleet'!
        active_view_after_row_click = page.get_attribute("#app-shell", "data-active-view")
        assert active_view_after_row_click == "fleet", (
            f"C4 UX defect: clicking a fleet table row in Chief Mechanic tab unexpectedly yanked active view "
            f"from 'fleet' to '{active_view_after_row_click}', pushing the B2 trend chart off-screen before review. "
            f"Only explicit 'Открыть ТС в рабочем окне' should switch to 'work'."
        )

        # Explicit workspace handoff button DOES switch to 'work' with selected vehicle.
        page.locator(f'[data-open-vehicle-workspace="{target_vid}"]').click()
        assert page.get_attribute("#app-shell", "data-active-view") == "work"
        assert page.input_value("#vehicle-select") == target_vid
        assert tracker["page_errors"] == []
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 12. FULL-STACK INTEGRATED BACKEND E2E (B1 A-B-A + Reload + Live B2/B3/C4)
#     Skips honestly on baseline 603fe9e backend; runs un-intercepted on 6a285b3 + 603fe9e!
# ---------------------------------------------------------------------------


def test_tgk_12_fullstack_integrated_b1_aba_reload_and_b2_b3_c4_live_backend(
    tgk_stack: LoopbackStack,
) -> None:
    """Full-stack live integrated test: HttpOnly cookie, B1 A->B->A, reload, and live 50-vehicle B2/B3/C4."""
    missing: list[str] = []
    if not tgk_stack.has_auth_session:
        missing.append("POST /api/v1/auth/session (02-memory)")
    if not tgk_stack.capabilities.get("b3_fleet_enabled"):
        missing.append("capabilities.b3_fleet_enabled=true (03-fleet)")
    if not tgk_stack.capabilities.get("history_enabled"):
        missing.append("capabilities.history_enabled=true (03-fleet)")
    if missing:
        pytest.skip(
            "BASELINE_BACKEND_LIMITATION: pinned design 603fe9e runs on baseline 402a910 backend without "
            + ", ".join(missing)
            + ". Run on combined 6a285b3 + 603fe9e candidate for full-stack execution."
        )

    ctx, page, tracker = _open_page(tgk_stack)
    try:
        before_toir = tgk_stack.toir_count()

        # 1. Verify HttpOnly cookie auth with zero token disclosure in Web Storage or document.cookie.
        storage_check = page.evaluate(
            """() => ({
              ssToken: sessionStorage.getItem('dm_chat_token'),
              lsToken: localStorage.getItem('dm_chat_token'),
              docCookie: document.cookie,
            })"""
        )
        assert storage_check["ssToken"] is None
        assert storage_check["lsToken"] is None
        assert "dm_session" not in storage_check["docCookie"]

        # 2. Vehicle A -> diagnose + unique user message.
        vid_a, sid_a = tgk_stack.targets["c1_pair"]
        _select_and_diagnose(page, vid_a, sid_a)
        page.wait_for_selector("#verdict-card .badge-anomaly", timeout=5000)
        marker_a = "Уникальная заметка по машине А (тест A-B-A)"
        with page.expect_response(lambda r: "/messages" in r.url and r.request.method == "POST"):
            page.fill("#chat-input", marker_a)
            page.click("#btn-send")
        assert marker_a in page.locator("#chat-timeline").inner_text()

        # 3. Switch to Vehicle B -> zero Vehicle A messages or diagnosis leaked!
        vid_b, sid_b = tgk_stack.targets["second_vehicle_pair"]
        _select_vehicle_and_session(page, vid_b, sid_b)
        assert marker_a not in page.locator("#chat-timeline").inner_text()

        # 4. Switch back to Vehicle A -> Vehicle A dialog & diagnosis restored intact!
        _select_vehicle_and_session(page, vid_a, sid_a)
        assert marker_a in page.locator("#chat-timeline").inner_text()
        assert page.locator("#verdict-card .badge-anomaly").count() == 1

        # 5. Browser reload -> HttpOnly cookie restores Vehicle A dialog, diagnosis, and #optional-memory-slot!
        page.reload(wait_until="networkidle")
        page.wait_for_function("() => !document.getElementById('vehicle-select').disabled", timeout=10000)
        assert page.input_value("#vehicle-select") == vid_a
        assert marker_a in page.locator("#chat-timeline").inner_text()
        assert page.locator("#verdict-card .badge-anomaly").count() == 1
        assert page.locator("#engine-slot .engine-inset").count() == 1
        assert page.eval_on_selector("#optional-memory-slot", "el => el.hidden") is False

        # 6. Live 50-vehicle C4 Chief Mechanic flow + B2 history trend drilldown.
        page.wait_for_selector("#tab-fleet:not([hidden])", timeout=5000)
        page.click("#tab-fleet")
        page.wait_for_selector('#optional-fleet-slot [data-triage-filter="all"] .fleet-kpi-val', timeout=5000)
        kpi_all = page.locator('#optional-fleet-slot [data-triage-filter="all"] .fleet-kpi-val').inner_text().strip()
        assert int(kpi_all) == 50
        page.click('#optional-fleet-slot [data-triage-filter="quarantine"]')
        page.wait_for_selector('#fleet-priority-table tbody tr[data-triage-status="quarantine"]', timeout=5000)
        top_btn = page.locator('#fleet-priority-table tbody tr[data-triage-status="quarantine"] .fleet-veh-btn').first
        top_vid = top_btn.get_attribute("data-vehicle-select")
        with page.expect_response(
            lambda r: f"/vehicles/{top_vid}/history" in r.url and r.request.method == "GET"
        ) as h_resp:
            top_btn.click()
        assert h_resp.value.status == 200
        assert h_resp.value.json()["trend"]["forecast_included"] is False
        page.wait_for_selector("#optional-fleet-slot .trend-svg", timeout=5000)
        page.wait_for_selector('#optional-fleet-slot [data-trend-explanation="true"]', timeout=5000)

        assert tgk_stack.toir_count() == before_toir
        assert tracker["csp_errors"] == []
        assert tracker["console_errors"] == []
        assert tracker["page_errors"] == []
    finally:
        ctx.close()
