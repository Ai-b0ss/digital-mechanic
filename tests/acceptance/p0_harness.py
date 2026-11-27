"""Reproducible P0 acceptance harness for official 195 pairs, real local HTTP, and official Mock ML/TOiR.

Loads official hackathon archive / mock services strictly from a local path outside Git
and runs everything against temporary directories and isolated SQLite databases.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn

# Independent domain matrices (defined from TZ v6 / engine specifications, not imported from backend internals).
ENGINE_MODEL_TO_GROUP: dict[str, str] = {
    "ЯМЗ-236М2": "G1",
    "ЯМЗ-536": "G2",
    "ЗМЗ-5234.10": "G3",
    "ЗМЗ-40904.10": "G4",
    "ЗМЗ-40905.10": "G4",
}

INCOMPATIBLE_ENGINE_FAULT_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        # Diesel G1/G2 cannot have petrol ignition/injection/chain faults
        ("G1", "F12"),
        ("G1", "F13"),
        ("G1", "F14"),
        ("G2", "F12"),
        ("G2", "F13"),
        ("G2", "F14"),
        # Petrol G3/G4 cannot have diesel fuel / turbocharger faults
        ("G3", "F08"),
        ("G3", "F09"),
        ("G4", "F08"),
        ("G4", "F09"),
        # Naturally aspirated G1 has no turbocharger (F09) and no EGR (F11)
        ("G1", "F09"),
        ("G1", "F11"),
        # G4 ZMZ-409 has no EGR (F11)
        ("G4", "F11"),
    }
)

NOT_COVERED_ENGINE_FAULT_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("G3", "F10"),
        ("G4", "F10"),
        ("G2", "F07"),
        ("G3", "F07"),
        ("G4", "F07"),
    }
)

EXACT_TOIR_WIRE_KEYS: frozenset[str] = frozenset(
    {
        "vehicle_id",
        "session_id",
        "anomaly_type",
        "conclusion",
        "urgency",
        "operations",
        "spare_parts",
        "references",
    }
)

EXACT_TOIR_REFERENCE_KEYS: frozenset[str] = frozenset({"manual", "pdf_page"})

CANONICAL_DOCUMENT_IDS_BY_GROUP: dict[str, frozenset[str]] = {
    "G1": frozenset({"G1-YAMZ236M2-OP", "G1-YAMZ236M2-REP"}),
    "G2": frozenset({"G2-YAMZ536-OP", "G2-YAMZ536-REP"}),
    "G3": frozenset({"G3-ZMZ5234-REP"}),
    "G4": frozenset({"G4-ZMZ409-COMB"}),
}

SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "chat_token",
        "x-chat-token",
        "authorization",
        "api_key",
        "token",
        "secret",
        "password",
    }
)


def redact_secrets(value: Any) -> Any:
    """Recursively redact sensitive keys before persisting or printing HTTP traces."""
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if str(k).lower() in SENSITIVE_KEYS:
                cleaned[str(k)] = "[REDACTED]"
            else:
                cleaned[str(k)] = redact_secrets(v)
        return cleaned
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    return value


@dataclass(frozen=True)
class OfficialPairExpectation:
    """Independent expected outcome for one (vehicle_id, session_id) pair."""

    vehicle_id: str
    session_id: str
    engine_model: str
    engine_group: str
    ml_status: str
    signal_quality: str
    anomaly_type: str | None
    anomaly_score: float | None
    confidence: float | None
    expected_state: str
    expected_can_draft: bool
    expected_requires_ack: bool
    category: str


@dataclass
class OfficialMockBundle:
    """Extracted official mock services and datasets stored in a temporary directory."""

    root_dir: Path
    vehicles_path: Path
    fault_types_path: Path
    vehicles_data: dict[str, Any]
    fault_types_data: list[dict[str, Any]]
    expectations: list[OfficialPairExpectation]
    source_description: str


@dataclass
class CapturedHttpExchange:
    """One physical HTTP exchange observed by the ASGI spy wrapper."""

    method: str
    path: str
    status_code: int
    request_json: Any
    response_json: Any


def find_free_port() -> int:
    """Allocate an ephemeral free TCP port on 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def discover_official_archive_path() -> Path | None:
    """Locate the official hackathon archive or mock zip from env vars or standard local path."""
    for env_name in ("DM_OFFICIAL_MOCK_DIR", "DM_OFFICIAL_ARCHIVE_PATH"):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            candidate = Path(raw).expanduser()
            if candidate.exists():
                return candidate

    default_downloads = Path.home() / "Downloads"
    for name in ("007_хакатон_ИИ.zip", "neurodvs_hackathon_mock_2026-11-16.zip"):
        candidate = default_downloads / name
        if candidate.is_file():
            return candidate
    return None


def _extract_mock_zip_bytes(zip_bytes: bytes, dest_dir: Path) -> Path:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        zf.extractall(dest_dir)
    # Find directory containing mock_ml/app.py
    for p in dest_dir.rglob("mock_ml"):
        if p.is_dir() and (p / "app.py").is_file():
            return p.parent
    raise FileNotFoundError(f"Could not locate mock_ml/app.py after extracting archive into {dest_dir}")


def build_official_195_expectations(
    vehicles_data: Mapping[str, Any],
    *,
    warning_confidence_threshold: float = 0.65,
) -> list[OfficialPairExpectation]:
    """Compute independent expected outcomes for all vehicle/session pairs."""
    expectations: list[OfficialPairExpectation] = []
    for vehicle in vehicles_data.get("vehicles", []):
        vid = str(vehicle["vehicle_id"])
        engine_model = str(vehicle.get("engine_model") or vehicle.get("engine"))
        engine_group = ENGINE_MODEL_TO_GROUP[engine_model]
        for sess in vehicle.get("sessions", []):
            sid = str(sess["session_id"])
            status = str(sess["status"])
            sq = str(sess["signal_quality"])
            atype = sess.get("anomaly_type")
            ascore = sess.get("anomaly_score")
            conf = sess.get("confidence")

            if status == "check_failed" or sq == "bad":
                expected_state = "RECORDING_FAILURE"
                can_draft = False
                req_ack = False
                category = "bad_or_check_failed"
            elif status == "normal":
                expected_state = "NORMAL"
                can_draft = False
                req_ack = False
                category = "normal"
            elif (engine_group, str(atype)) in INCOMPATIBLE_ENGINE_FAULT_PAIRS:
                expected_state = "INSUFFICIENT_EVIDENCE"
                can_draft = False
                req_ack = False
                category = "physically_impossible"
            elif (engine_group, str(atype)) in NOT_COVERED_ENGINE_FAULT_PAIRS:
                expected_state = "INSUFFICIENT_EVIDENCE"
                can_draft = False
                req_ack = False
                category = "not_covered_in_manual"
            else:
                expected_state = "DIAGNOSED_ANOMALY"
                can_draft = True
                req_ack = bool(
                    sq == "warning"
                    or (conf is not None and float(conf) < warning_confidence_threshold)
                    or (ascore is not None and float(ascore) < 0.50)
                )
                category = "supported_anomaly_ack" if req_ack else "supported_anomaly_direct"

            expectations.append(
                OfficialPairExpectation(
                    vehicle_id=vid,
                    session_id=sid,
                    engine_model=engine_model,
                    engine_group=engine_group,
                    ml_status=status,
                    signal_quality=sq,
                    anomaly_type=atype,
                    anomaly_score=ascore,
                    confidence=conf,
                    expected_state=expected_state,
                    expected_can_draft=can_draft,
                    expected_requires_ack=req_ack,
                    category=category,
                )
            )
    return expectations


@contextmanager
def load_official_mock_bundle(archive_or_dir: Path | None = None) -> Iterator[OfficialMockBundle]:
    """Load official Mock ML/TOiR and 195-pair dataset into an isolated temporary directory."""
    source = archive_or_dir or discover_official_archive_path()
    if source is None or not source.exists():
        raise FileNotFoundError(
            "Official archive not found. Set DM_OFFICIAL_ARCHIVE_PATH or DM_OFFICIAL_MOCK_DIR."
        )

    with tempfile.TemporaryDirectory(prefix="dm_p0_official_mock_") as tmp_str:
        tmp_dir = Path(tmp_str)
        if source.is_dir():
            mock_root = source
        elif source.is_file() and source.suffix.lower() == ".zip":
            with zipfile.ZipFile(source) as outer:
                names = outer.namelist()
                inner_mock = next((n for n in names if "neurodvs_hackathon_mock" in n and n.endswith(".zip")), None)
                if inner_mock is not None:
                    mock_root = _extract_mock_zip_bytes(outer.read(inner_mock), tmp_dir)
                else:
                    outer.extractall(tmp_dir)
                    mock_root = next(
                        (p.parent for p in tmp_dir.rglob("mock_ml") if (p / "app.py").is_file()),
                        tmp_dir,
                    )
        else:
            raise ValueError(f"Unsupported official archive source: {source}")

        vehicles_path = mock_root / "data" / "vehicles.json"
        fault_types_path = mock_root / "data" / "fault_types.json"
        if not vehicles_path.is_file() or not fault_types_path.is_file():
            raise FileNotFoundError(f"Official mock data files missing in {mock_root}")

        vehicles_data = json.loads(vehicles_path.read_text(encoding="utf-8"))
        fault_types_data = json.loads(fault_types_path.read_text(encoding="utf-8"))
        expectations = build_official_195_expectations(vehicles_data)

        yield OfficialMockBundle(
            root_dir=mock_root,
            vehicles_path=vehicles_path,
            fault_types_path=fault_types_path,
            vehicles_data=vehicles_data,
            fault_types_data=fault_types_data,
            expectations=expectations,
            source_description=str(source.name),
        )


def _load_module_from_file(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_official_mock_apps(bundle: OfficialMockBundle) -> tuple[Any, Any]:
    """Import fresh instances of the official mock_ml.app and mock_toir.app modules."""
    os.environ["MOCK_DATA_PATH"] = str(bundle.vehicles_path)
    os.environ["MOCK_FAULTS_PATH"] = str(bundle.fault_types_path)
    suffix = f"_{time.time_ns()}"
    ml_mod = _load_module_from_file(f"official_mock_ml_{suffix}", bundle.root_dir / "mock_ml" / "app.py")
    toir_mod = _load_module_from_file(f"official_mock_toir_{suffix}", bundle.root_dir / "mock_toir" / "app.py")
    return ml_mod, toir_mod


class PhysicalMockMLWrapper:
    """ASGI wrapper around official mock_ml.app supporting physical call counting and controlled overrides."""

    def __init__(self, inner_app: Any) -> None:
        self.inner_app = inner_app
        self.overrides: dict[tuple[str, str], dict[str, Any]] = {}
        self.delay_by_pair: dict[tuple[str, str], float] = {}
        self.exchanges: list[CapturedHttpExchange] = []
        self._lock = threading.Lock()

    def set_override(self, vehicle_id: str, session_id: str, response_payload: dict[str, Any]) -> None:
        with self._lock:
            self.overrides[(vehicle_id, session_id)] = dict(response_payload)

    def clear_overrides(self) -> None:
        with self._lock:
            self.overrides.clear()
            self.delay_by_pair.clear()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.inner_app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        path = scope.get("path", "")
        body_chunks: list[bytes] = []
        more_body = True
        while more_body:
            event = await receive()
            if event["type"] == "http.request":
                body_chunks.append(event.get("body", b""))
                more_body = bool(event.get("more_body", False))
            else:
                more_body = False
        raw_body = b"".join(body_chunks)
        req_json: Any = None
        if raw_body:
            try:
                req_json = json.loads(raw_body.decode("utf-8"))
            except ValueError:
                req_json = raw_body.decode("utf-8", errors="replace")

        if method == "POST" and path == "/diagnose" and isinstance(req_json, dict):
            key = (str(req_json.get("vehicle_id", "")), str(req_json.get("session_id", "")))
            with self._lock:
                delay = self.delay_by_pair.get(key, 0.0)
                override = self.overrides.get(key)
            if delay > 0:
                import anyio

                await anyio.sleep(delay)
            if override is not None:
                resp_bytes = json.dumps(override, ensure_ascii=False).encode("utf-8")
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(resp_bytes)).encode("ascii")),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": resp_bytes, "more_body": False})
                with self._lock:
                    self.exchanges.append(
                        CapturedHttpExchange(
                            method=method,
                            path=path,
                            status_code=200,
                            request_json=req_json,
                            response_json=override,
                        )
                    )
                return

        sent_flag = False

        async def _replay_receive() -> dict[str, Any]:
            nonlocal sent_flag
            if not sent_flag:
                sent_flag = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            return {"type": "http.disconnect"}

        resp_status = 500
        resp_chunks: list[bytes] = []

        async def _capture_send(message: dict[str, Any]) -> None:
            nonlocal resp_status
            if message["type"] == "http.response.start":
                resp_status = int(message["status"])
            elif message["type"] == "http.response.body":
                resp_chunks.append(message.get("body", b""))
            await send(message)

        await self.inner_app(scope, _replay_receive, _capture_send)
        resp_raw = b"".join(resp_chunks)
        resp_json: Any = None
        if resp_raw:
            try:
                resp_json = json.loads(resp_raw.decode("utf-8"))
            except ValueError:
                resp_json = resp_raw.decode("utf-8", errors="replace")
        with self._lock:
            self.exchanges.append(
                CapturedHttpExchange(
                    method=method,
                    path=path,
                    status_code=resp_status,
                    request_json=req_json,
                    response_json=resp_json,
                )
            )


class PhysicalMockTOiRWrapper:
    """ASGI wrapper around official mock_toir.app counting every physical POST /tickets."""

    def __init__(self, inner_app: Any) -> None:
        self.inner_app = inner_app
        self.exchanges: list[CapturedHttpExchange] = []
        self.fault_mode: str | None = None  # None | "malformed_201" | "delay_timeout"
        self.delay_seconds: float = 0.0
        self._lock = threading.Lock()

    @property
    def post_tickets_count(self) -> int:
        with self._lock:
            return sum(1 for ex in self.exchanges if ex.method == "POST" and ex.path == "/tickets")

    def post_exchanges(self) -> list[CapturedHttpExchange]:
        with self._lock:
            return [ex for ex in self.exchanges if ex.method == "POST" and ex.path == "/tickets"]

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.inner_app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        path = scope.get("path", "")
        body_chunks: list[bytes] = []
        more_body = True
        while more_body:
            event = await receive()
            if event["type"] == "http.request":
                body_chunks.append(event.get("body", b""))
                more_body = bool(event.get("more_body", False))
            else:
                more_body = False
        raw_body = b"".join(body_chunks)
        req_json: Any = None
        if raw_body:
            try:
                req_json = json.loads(raw_body.decode("utf-8"))
            except ValueError:
                req_json = raw_body.decode("utf-8", errors="replace")

        if method == "POST" and path == "/tickets":
            with self._lock:
                mode = self.fault_mode
                delay = self.delay_seconds
            if mode == "delay_timeout" and delay > 0:
                import anyio

                await anyio.sleep(delay)
            if mode == "malformed_201":
                bad_body = b"{malformed-json"
                await send(
                    {
                        "type": "http.response.start",
                        "status": 201,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(bad_body)).encode("ascii")),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": bad_body, "more_body": False})
                with self._lock:
                    self.exchanges.append(
                        CapturedHttpExchange(
                            method=method,
                            path=path,
                            status_code=201,
                            request_json=req_json,
                            response_json="{malformed-json",
                        )
                    )
                return

        sent_flag = False

        async def _replay_receive() -> dict[str, Any]:
            nonlocal sent_flag
            if not sent_flag:
                sent_flag = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            return {"type": "http.disconnect"}

        resp_status = 500
        resp_chunks: list[bytes] = []

        async def _capture_send(message: dict[str, Any]) -> None:
            nonlocal resp_status
            if message["type"] == "http.response.start":
                resp_status = int(message["status"])
            elif message["type"] == "http.response.body":
                resp_chunks.append(message.get("body", b""))
            await send(message)

        await self.inner_app(scope, _replay_receive, _capture_send)
        resp_raw = b"".join(resp_chunks)
        resp_json: Any = None
        if resp_raw:
            try:
                resp_json = json.loads(resp_raw.decode("utf-8"))
            except ValueError:
                resp_json = resp_raw.decode("utf-8", errors="replace")
        with self._lock:
            self.exchanges.append(
                CapturedHttpExchange(
                    method=method,
                    path=path,
                    status_code=resp_status,
                    request_json=req_json,
                    response_json=resp_json,
                )
            )


@contextmanager
def run_local_uvicorn(
    asgi_app: Any,
    *,
    health_path: str = "/health",
    startup_timeout_s: float = 15.0,
) -> Iterator[str]:
    """Start an ASGI app on an ephemeral 127.0.0.1 port and stop it cleanly on exit."""
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(
        asgi_app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + startup_timeout_s
        ready = False
        while time.monotonic() < deadline:
            try:
                with httpx.Client(timeout=1.5, trust_env=False) as probe:
                    resp = probe.get(f"{base_url}{health_path}")
                    if resp.status_code == 200:
                        ready = True
                        break
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        if not ready:
            raise TimeoutError(f"Local uvicorn server at {base_url}{health_path} failed to become ready")
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=8.0)


@dataclass
class HttpTraceRecorder:
    """Records sanitized HTTP client calls for acceptance evidence (zero secrets)."""

    entries: list[dict[str, Any]] = field(default_factory=list)

    def request(
        self,
        client: httpx.Client,
        method: str,
        path: str,
        *,
        label: str = "",
        json_body: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        resp = client.request(method, path, json=json_body, headers=headers)
        try:
            resp_payload: Any = resp.json()
        except ValueError:
            resp_payload = resp.text[:300]
        self.entries.append(
            {
                "label": label,
                "method": method,
                "path": path,
                "request_headers": redact_secrets(dict(headers or {})),
                "request_json": redact_secrets(json_body),
                "status_code": resp.status_code,
                "correlation_id": resp.headers.get("X-Correlation-ID"),
                "response_json": redact_secrets(resp_payload),
            }
        )
        return resp
