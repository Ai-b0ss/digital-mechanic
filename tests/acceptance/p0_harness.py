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

# Official 6-manual corpus contract: exact document_id, physical page count (total 1743), and PDF SHA-256.
OFFICIAL_MANUAL_SHA_AND_PAGES: dict[str, tuple[int, str]] = {
    "G1-YAMZ236M2-OP": (172, "4268a9519e02a668a826fe6d154de0360f6767015868ca2de7410ba570d73dd1"),
    "G1-YAMZ236M2-REP": (287, "231e067ea9d220dec0ab7629bf19fbbf59d29e01d81e9f3bf5b0b1dee76a141b"),
    "G2-YAMZ536-OP": (285, "402bc070b9f63d9aab3058e44e8418fcfaf5b9198f7a22a4cc93d9bbef94a7c3"),
    "G2-YAMZ536-REP": (603, "9b8b920c6757ee2492d97d0d29159507219997ba05678d835d778ba25e402828"),
    "G3-ZMZ5234-REP": (158, "1abd24d9c7f81167a895bec4372bc439e85995aa6207349d8b6e8edb4eac9c09"),
    "G4-ZMZ409-COMB": (238, "99cf64334c578d668ce67bc4c9a1d7b0bb1e9c59ddac982b6061ea18533a7147"),
}
OFFICIAL_CORPUS_TOTAL_PAGES: int = 1743
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE_INDEX_DIR: Path = REPO_ROOT / "fixtures" / "index"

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


@dataclass(frozen=True)
class IndexVerificationResult:
    """Verification summary of a manual index directory (fixture vs official 6-SHA / 1743-page corpus)."""

    index_dir: str
    index_version: str
    snapshot_id: str
    integrity_verified: bool
    integrity_error: str | None
    documents_count: int
    matched_sha_count: int
    sha_mismatches: dict[str, dict[str, str]]
    page_count_mismatches: dict[str, dict[str, int]]
    manifest_total_pages: int
    documents_pages_sum: int
    total_chunks: int
    indexed_unique_pages: int
    is_official_complete: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index_dir": self.index_dir,
            "index_version": self.index_version,
            "snapshot_id": self.snapshot_id,
            "integrity_verified": self.integrity_verified,
            "integrity_error": self.integrity_error,
            "documents_count": self.documents_count,
            "matched_sha_count": self.matched_sha_count,
            "sha_mismatches": self.sha_mismatches,
            "page_count_mismatches": self.page_count_mismatches,
            "manifest_total_pages": self.manifest_total_pages,
            "documents_pages_sum": self.documents_pages_sum,
            "total_chunks": self.total_chunks,
            "indexed_unique_pages": self.indexed_unique_pages,
            "is_official_complete": self.is_official_complete,
        }


def resolve_index_dir(
    explicit_index_dir: Path | None = None,
    *,
    mode: str = "auto",
) -> tuple[Path, str]:
    """Resolve index directory and effective mode ('fixture' or 'official').

    Priority:
      1. explicit_index_dir (--index-dir)
      2. DM_OFFICIAL_INDEX_DIR environment variable (when mode in {'auto', 'official'})
      3. fixtures/index (when mode in {'auto', 'fixture'})
    """
    if explicit_index_dir is not None:
        resolved = explicit_index_dir.expanduser().resolve()
        eff_mode = mode if mode in ("fixture", "official") else (
            "official" if inspect_index_dir(resolved).is_official_complete else "fixture"
        )
        return resolved, eff_mode

    env_official = os.environ.get("DM_OFFICIAL_INDEX_DIR", "").strip()
    if mode == "official":
        if not env_official:
            raise FileNotFoundError(
                "Official index mode requested, but neither --index-dir nor DM_OFFICIAL_INDEX_DIR is set."
            )
        resolved = Path(env_official).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"DM_OFFICIAL_INDEX_DIR does not exist: {resolved}")
        return resolved, "official"

    if mode == "auto" and env_official:
        resolved = Path(env_official).expanduser().resolve()
        if resolved.exists():
            return resolved, "official"

    return DEFAULT_FIXTURE_INDEX_DIR, "fixture"


def inspect_index_dir(index_dir: Path, *, verify_integrity: bool = True) -> IndexVerificationResult:
    """Inspect index via IndexStore.load(verify_integrity=True) plus 6-SHA & 1743-page official checks."""
    from rag.index_store import IndexStore

    integrity_verified = False
    integrity_error: str | None = None
    if verify_integrity:
        try:
            IndexStore.load(index_dir, verify_integrity=True)
            integrity_verified = True
        except Exception as exc:
            integrity_error = f"{type(exc).__name__}: {exc}"

    current_path = index_dir / "CURRENT.json"
    if not current_path.is_file():
        raise FileNotFoundError(f"Missing CURRENT.json in index directory: {index_dir}")
    current = json.loads(current_path.read_text(encoding="utf-8"))
    manifest_path = index_dir / current["manifest_path"]
    chunks_path = index_dir / current["chunks_path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    docs = manifest.get("documents", [])
    docs_by_id = {str(d["document_id"]): d for d in docs if isinstance(d, Mapping) and "document_id" in d}

    sha_mismatches: dict[str, dict[str, str]] = {}
    page_mismatches: dict[str, dict[str, int]] = {}
    matched_sha = 0
    docs_pages_sum = 0

    for doc_id, (exp_pages, exp_sha) in OFFICIAL_MANUAL_SHA_AND_PAGES.items():
        rec = docs_by_id.get(doc_id)
        if rec is None:
            sha_mismatches[doc_id] = {"expected": exp_sha, "actual": "<missing>"}
            page_mismatches[doc_id] = {"expected": exp_pages, "actual": 0}
            continue
        act_sha = str(rec.get("sha256", "")).strip().lower()
        act_pages = int(rec.get("pages", 0))
        docs_pages_sum += act_pages
        if act_sha == exp_sha:
            matched_sha += 1
        else:
            sha_mismatches[doc_id] = {"expected": exp_sha, "actual": act_sha}
        if act_pages != exp_pages:
            page_mismatches[doc_id] = {"expected": exp_pages, "actual": act_pages}

    unique_pages: set[tuple[str, int]] = set()
    total_chunks = 0
    if chunks_path.is_file():
        with chunks_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                total_chunks += 1
                obj = json.loads(line)
                did = obj.get("document_id")
                pg = obj.get("pdf_page")
                if isinstance(did, str) and isinstance(pg, int):
                    unique_pages.add((did, pg))

    manifest_total_pages = int(manifest.get("total_pages", 0))
    is_official = (
        integrity_verified
        and len(docs) == len(OFFICIAL_MANUAL_SHA_AND_PAGES)
        and matched_sha == len(OFFICIAL_MANUAL_SHA_AND_PAGES)
        and not sha_mismatches
        and not page_mismatches
        and manifest_total_pages == OFFICIAL_CORPUS_TOTAL_PAGES
        and docs_pages_sum == OFFICIAL_CORPUS_TOTAL_PAGES
        and total_chunks > 100
    )

    return IndexVerificationResult(
        index_dir=str(index_dir),
        index_version=str(manifest.get("index_version", "")),
        snapshot_id=str(manifest.get("snapshot_id", "")),
        integrity_verified=integrity_verified,
        integrity_error=integrity_error,
        documents_count=len(docs),
        matched_sha_count=matched_sha,
        sha_mismatches=sha_mismatches,
        page_count_mismatches=page_mismatches,
        manifest_total_pages=manifest_total_pages,
        documents_pages_sum=docs_pages_sum,
        total_chunks=total_chunks,
        indexed_unique_pages=len(unique_pages),
        is_official_complete=is_official,
    )


def build_safe_mismatch_record(
    exp: OfficialPairExpectation,
    diag_response: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a secret/quote-free mismatch record separating observed divergence from suspected cause.

    Does NOT conflate ACK-category membership with a proven policy defect when RAG returned no evidence.
    """
    actual_state = str(diag_response.get("state", ""))
    evidence_items = diag_response.get("evidence")
    evidence_count = len(evidence_items) if isinstance(evidence_items, list) else 0
    sections = diag_response.get("sections")
    gap_reason: str | None = None
    checked_docs: list[str] = []
    if isinstance(sections, Mapping):
        gap = sections.get("evidence_gap")
        if isinstance(gap, Mapping):
            raw_reason = gap.get("reason_code")
            gap_reason = str(raw_reason) if raw_reason is not None else None
            raw_checked = gap.get("checked_documents")
            if isinstance(raw_checked, list):
                checked_docs = [str(d) for d in raw_checked]

    if exp.category in ("normal", "bad_or_check_failed", "physically_impossible", "not_covered_in_manual"):
        observed_divergence = "control_state_mismatch"
        suspected_cause = "control_policy_mismatch"
    elif actual_state == "INSUFFICIENT_EVIDENCE":
        observed_divergence = (
            "ack_anomaly_insufficient_evidence"
            if exp.expected_requires_ack
            else "direct_anomaly_insufficient_evidence"
        )
        suspected_cause = (
            "no_retrieved_evidence"
            if evidence_count == 0
            else "insufficient_evidence_with_retrieved_chunks"
        )
    else:
        observed_divergence = "other_state_mismatch"
        suspected_cause = "other_state_mismatch"

    return {
        "vehicle_id": exp.vehicle_id,
        "session_id": exp.session_id,
        "engine_model": exp.engine_model,
        "engine_group": exp.engine_group,
        "anomaly_type": exp.anomaly_type,
        "signal_quality": exp.signal_quality,
        "anomaly_score": exp.anomaly_score,
        "confidence": exp.confidence,
        "category": exp.category,
        "requires_ack_expected": exp.expected_requires_ack,
        "expected_state": exp.expected_state,
        "actual_state": actual_state,
        "evidence_count": evidence_count,
        "evidence_gap_reason": (
            gap_reason
            or ("NO_APPLICABLE_PROCEDURE" if actual_state == "INSUFFICIENT_EVIDENCE" else None)
        ),
        "checked_documents": checked_docs,
        "observed_divergence": observed_divergence,
        "suspected_cause": suspected_cause,
    }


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
