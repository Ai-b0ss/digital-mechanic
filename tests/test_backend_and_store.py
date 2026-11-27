"""Backend adapter, SQLite persistence store, concurrency, wire-contract, and security tests."""

from __future__ import annotations

import ast
import http.server
import io
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.fleet_catalog import FleetCatalog, FleetCatalogError
from backend.ml_client import (
    MLClient,
    MLContractError,
    MLNotFoundError,
    MLRequestCancelledError,
    MLServiceUnavailableError,
)
from backend.state_store import (
    ContextVersionConflictError,
    DraftVersionConflictError,
    InvalidStateTransitionError,
    LeaseFencingError,
    SQLiteStateStore,
    StaleDraftError,
    SubmissionConflictError,
)
from backend.toir_client import (
    TOiRClient,
    TOiRPayloadValidationError,
    TOiRRejectedError,
    TOiRRequestCancelledError,
    TOiRUnknownOutcomeError,
)
from config.settings import Settings
from contracts.models import (
    OFFICIAL_FAULT_TYPES,
    OFFICIAL_MANUALS,
    TOIR_REFERENCE_WIRE_ALLOWED_KEYS,
    TOIR_WIRE_ALLOWED_KEYS,
    URGENCY_OPERATIONAL_MEANINGS,
    AttemptRecord,
    ChatMessage,
    GroundedItem,
    MLDiagnosis,
    PriorityRationale,
    SessionState,
    SourceConflict,
    StructuredDiagnosticSections,
    SubmissionStatus,
    TicketDraft,
    TicketReference,
    compute_ml_fact_hash,
)
from contracts.ports import (
    FleetCatalogPort,
    MLClientPort,
    StateStorePort,
    TOiRClientPort,
)
from scripts import state as state_cli

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_reference(
    manual_index: int = 0,
    *,
    pdf_page: int = 37,
    chunk_id: str = "chunk-01",
    index_version: str = "idx-2026.11-v1",
    verbatim_quote: str = "На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде.",
) -> TicketReference:
    manual = OFFICIAL_MANUALS[manual_index]
    return TicketReference(
        document_id=manual.document_id,
        manual=manual.manual_citation,
        pdf_page=pdf_page,
        verbatim_quote=verbatim_quote,
        chunk_id=chunk_id,
        document_sha256=manual.sha256,
        document_version="1.0.0",
        index_version=index_version,
    )


def _make_ml_diagnosis(
    vehicle_id: str = "M333YK47",
    session_id: str = "S-0005",
    *,
    status: str = "anomaly",
    anomaly_type: str | None = "F08",
    anomaly_title: str | None = "Дизельная топливоподача",
    anomaly_score: float | None = 0.76,
    confidence: float | None = 0.73,
    signal_quality: str = "good",
    description: str = "Жёсткая работа с резким стуком в цилиндрах, дымный выхлоп",
) -> MLDiagnosis:
    return MLDiagnosis(
        vehicle_id=vehicle_id,
        session_id=session_id,
        status=status,  # type: ignore[arg-type]
        anomaly_type=anomaly_type,
        anomaly_title=anomaly_title,
        anomaly_score=anomaly_score,
        confidence=confidence,
        signal_quality=signal_quality,  # type: ignore[arg-type]
        description=description,
        model_version="mock-v1",
    )


def _make_draft(
    *,
    chat_id: str,
    draft_id: str = "draft-0001",
    draft_version: int = 1,
    context_version: int = 2,
    vehicle_id: str = "M333YK47",
    session_id: str = "S-0005",
    anomaly_type: str = "F08",
    urgency: str = "medium",
    conclusion: str = "Подозрение на отклонение дизельной топливоподачи; требуется проверка форсунок.",
    operation_text: str = "На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде.",
    reference: TicketReference | None = None,
    prohibition_reference: TicketReference | None = None,
    ml_diagnosis: MLDiagnosis | None = None,
    requires_ack: bool = False,
    inspection_acknowledged: bool = False,
    spare_parts: list[str] | None = None,
) -> TicketDraft:
    ref = reference or _make_reference()
    ml = ml_diagnosis or _make_ml_diagnosis(vehicle_id=vehicle_id, session_id=session_id)
    grounded = GroundedItem(
        text=operation_text,
        references=[ref],
        item_kind="check",
        required_conditions=["двигатель остановлен"],
    )
    explicit_prohibition = prohibition_reference is not None
    rationale = PriorityRationale(
        urgency=urgency,  # type: ignore[arg-type]
        operational_meaning=URGENCY_OPERATIONAL_MEANINGS[urgency],  # type: ignore[index]
        base_fault_urgency=urgency,  # type: ignore[arg-type]
        score_adjustment_note="Срочность определена по коду отклонения и данным диагностики.",
        explicit_dispatch_prohibition=explicit_prohibition,
        prohibition_reference=prohibition_reference,
    )
    refs = [ref]
    if prohibition_reference is not None and prohibition_reference not in refs:
        refs.append(prohibition_reference)
    draft = TicketDraft(
        draft_id=draft_id,
        draft_version=draft_version,
        version_hash="0" * 64,
        context_version=context_version,
        chat_id=chat_id,
        vehicle_id=vehicle_id,
        session_id=session_id,
        anomaly_type=anomaly_type,
        conclusion=conclusion,
        urgency=urgency,  # type: ignore[arg-type]
        urgency_rationale=rationale,
        operations=[operation_text],
        operation_evidence=[grounded],
        ml_fact_hash=compute_ml_fact_hash(ml),
        spare_parts=list(spare_parts) if spare_parts is not None else ["Уплотнительная шайба форсунки"],
        references=refs,
        can_submit=True,
        requires_ack=requires_ack,
        inspection_acknowledged=inspection_acknowledged,
        human_edited=False,
        evidence_gap=None,
    )
    return draft.with_computed_version_hash()


def _prepare_draft_ready_chat(
    store: SQLiteStateStore,
    *,
    vehicle_id: str = "M333YK47",
    session_id: str = "S-0005",
    engine_model: str = "ЯМЗ-236М2",
    draft_id: str = "draft-0001",
    requires_ack: bool = False,
    inspection_acknowledged: bool = False,
    prohibition_reference: TicketReference | None = None,
    reference: TicketReference | None = None,
    ml_diagnosis: MLDiagnosis | None = None,
) -> tuple[str, str, int, TicketDraft]:
    chat, token = store.create_chat_session()
    chat = store.transition_state(
        chat.chat_id,
        SessionState.SELECTED,
        expected_context_version=chat.context_version,
        increment_context=True,
        vehicle_id=vehicle_id,
        session_id=session_id,
        engine_model=engine_model,
    )
    chat = store.transition_state(
        chat.chat_id,
        SessionState.FETCHING_DIAGNOSIS,
        expected_context_version=chat.context_version,
    )
    ml = ml_diagnosis or _make_ml_diagnosis(vehicle_id=vehicle_id, session_id=session_id)
    store.save_session_diagnosis(
        chat.chat_id,
        expected_context_version=chat.context_version,
        diagnosis=ml,
    )
    chat = store.transition_state(
        chat.chat_id,
        SessionState.DIAGNOSED_ANOMALY,
        expected_context_version=chat.context_version,
    )
    draft = _make_draft(
        chat_id=chat.chat_id,
        draft_id=draft_id,
        context_version=chat.context_version,
        vehicle_id=vehicle_id,
        session_id=session_id,
        requires_ack=requires_ack,
        inspection_acknowledged=inspection_acknowledged,
        prohibition_reference=prohibition_reference,
        reference=reference,
        ml_diagnosis=ml,
    )
    saved = store.save_draft(draft)
    target_state = SessionState.NEEDS_ACK if requires_ack and not inspection_acknowledged else SessionState.DRAFT_READY
    chat = store.transition_state(
        chat.chat_id,
        target_state,
        expected_context_version=chat.context_version,
        active_draft_id=saved.draft_id,
    )
    return chat.chat_id, token, chat.context_version, saved


@contextmanager
def _open_optional_official_mock_root() -> Iterator[Path | None]:
    """Open read-only external mock archive when DM_OFFICIAL_MOCK_DIR or DM_OFFICIAL_MOCK_ZIP is set."""
    env_dir = os.environ.get("DM_OFFICIAL_MOCK_DIR", "").strip()
    if env_dir:
        root = Path(env_dir)
        if (root / "data" / "vehicles.json").is_file():
            yield root
            return

    env_zip = os.environ.get("DM_OFFICIAL_MOCK_ZIP", "").strip()
    if not env_zip:
        yield None
        return
    zip_path = Path(env_zip)
    if not zip_path.is_file():
        yield None
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(zip_path) as zf:
            nested = next((n for n in zf.namelist() if n.endswith(".zip") and "mock" in n.lower()), None)
            if nested is not None:
                with zipfile.ZipFile(io.BytesIO(zf.read(nested))) as inner:
                    inner.extractall(tmp_path)
            else:
                zf.extractall(tmp_path)
        matches = list(tmp_path.rglob("vehicles.json"))
        if not matches:
            yield None
            return
        yield matches[0].parent.parent


def _load_official_mock_apps(mock_root: Path) -> tuple[Any, Any]:
    prev_path = list(sys.path)
    prev_mock_data = os.environ.get("MOCK_DATA_PATH")
    os.environ["MOCK_DATA_PATH"] = str(mock_root / "data" / "vehicles.json")
    sys.path.insert(0, str(mock_root))
    try:
        for mod_name in ("mock_ml.app", "mock_ml", "mock_toir.app", "mock_toir"):
            sys.modules.pop(mod_name, None)
        from mock_ml.app import app as ml_app  # type: ignore[import-not-found]
        from mock_toir.app import app as toir_app  # type: ignore[import-not-found]

        return ml_app, toir_app
    finally:
        sys.path[:] = prev_path
        if prev_mock_data is None:
            os.environ.pop("MOCK_DATA_PATH", None)
        else:
            os.environ["MOCK_DATA_PATH"] = prev_mock_data


class _LoopbackHTTPServer:
    """Minimal threaded loopback HTTP server for wire-contract integration tests."""

    def __init__(self, handler_cls: type[http.server.BaseHTTPRequestHandler]) -> None:
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> _LoopbackHTTPServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Persistence & Concurrency Tests (T-ST-01 .. T-ST-11)
# ---------------------------------------------------------------------------


def test_t_st_01_check_constraint_rejects_invalid_status_unknown(tmp_path: Path) -> None:
    """T-ST-01: SQLite CHECK constraint rejects invalid submission status 'UNKNOWN'."""
    db_path = tmp_path / "t_st_01.sqlite3"
    store = SQLiteStateStore(db_path)
    try:
        assert isinstance(store, StateStorePort)
        chat_id, _token, _cv, draft = _prepare_draft_ready_chat(store)
        payload_json = json.dumps(draft.to_toir_payload(), ensure_ascii=False)

        conn = sqlite3.connect(str(db_path), isolation_level=None)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO ticket_submissions (
                        submission_id, chat_id, draft_id, draft_version, version_hash,
                        vehicle_id, session_id, idempotency_key, lease_generation,
                        status, payload_json, correlation_id, created_at, updated_at
                    )
                    VALUES (
                        'sub-bad', ?, ?, 1, ?, ?, ?, 'idem-bad', 1, 'UNKNOWN',
                        ?, 'corr-1', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z'
                    )
                    """,
                    (chat_id, draft.draft_id, draft.version_hash, draft.vehicle_id, draft.session_id, payload_json),
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "UPDATE chat_sessions SET state = 'AWAITING_CONFIRMATION' WHERE chat_id = ?",
                    (chat_id,),
                )
        finally:
            conn.close()
    finally:
        store.close_all()


def test_t_st_02_retry_allowed_after_submit_failed_with_incremented_lease(tmp_path: Path) -> None:
    """T-ST-02: Partial unique index permits retry after SUBMIT_FAILED with incremented lease_generation."""
    db_path = tmp_path / "t_st_02.sqlite3"
    store = SQLiteStateStore(db_path)
    try:
        chat_id, _token, _cv, draft = _prepare_draft_ready_chat(store)

        sub1 = store.acquire_submission_lock(chat_id, draft, "idem-attempt-1", "corr-1")
        assert sub1.status == SubmissionStatus.SUBMITTING
        assert sub1.lease_generation == 1

        # Stale lease generation cannot finalize active submission.
        with pytest.raises(LeaseFencingError):
            store.finalize_submission(
                sub1.submission_id,
                lease_generation=99,
                status=SubmissionStatus.SUBMIT_FAILED,
                http_status=502,
                error_code="TOIR_REJECTED",
            )

        failed = store.finalize_submission(
            sub1.submission_id,
            lease_generation=sub1.lease_generation,
            status=SubmissionStatus.SUBMIT_FAILED,
            http_status=502,
            error_code="TOIR_REJECTED",
        )
        assert failed.status == SubmissionStatus.SUBMIT_FAILED
        session = store.get_chat_session(chat_id)
        assert session is not None
        assert session.state == SessionState.SUBMIT_FAILED

        sub2 = store.acquire_submission_lock(chat_id, draft, "idem-attempt-2", "corr-2")
        assert sub2.status == SubmissionStatus.SUBMITTING
        assert sub2.lease_generation == 2

        submitted = store.finalize_submission(
            sub2.submission_id,
            lease_generation=sub2.lease_generation,
            status=SubmissionStatus.SUBMITTED,
            external_ticket_id="TKT-0001",
            http_status=201,
        )
        assert submitted.status == SubmissionStatus.SUBMITTED
        assert submitted.external_ticket_id == "TKT-0001"
        assert submitted.lease_generation == 2
        session_after = store.get_chat_session(chat_id)
        assert session_after is not None
        assert session_after.state == SessionState.SUBMITTED
    finally:
        store.close_all()


def test_t_st_03_partial_unique_index_blocks_concurrent_duplicate_submitting(tmp_path: Path) -> None:
    """T-ST-03: Partial unique index blocks duplicate active SUBMITTING on (vehicle_id, session_id)."""
    db_path = tmp_path / "t_st_03.sqlite3"
    store = SQLiteStateStore(db_path)
    try:
        chat_id_1, _t1, _cv1, draft_1 = _prepare_draft_ready_chat(
            store, vehicle_id="M333YK47", session_id="S-0005", draft_id="draft-a"
        )
        chat_id_2, _t2, _cv2, draft_2 = _prepare_draft_ready_chat(
            store, vehicle_id="M333YK47", session_id="S-0005", draft_id="draft-b"
        )

        lock_1 = store.acquire_submission_lock(chat_id_1, draft_1, "idem-1", "corr-1")
        assert lock_1.status == SubmissionStatus.SUBMITTING

        with pytest.raises(SubmissionConflictError) as exc_info:
            store.acquire_submission_lock(chat_id_2, draft_2, "idem-2", "corr-2")

        assert exc_info.value.code == "SUBMISSION_IN_PROGRESS"
        assert exc_info.value.existing_status == SubmissionStatus.SUBMITTING
        assert isinstance(exc_info.value.__cause__, sqlite3.IntegrityError)

        # Second chat remains cleanly in DRAFT_READY because transaction rolled back.
        chat_2 = store.get_chat_session(chat_id_2)
        assert chat_2 is not None
        assert chat_2.state == SessionState.DRAFT_READY
    finally:
        store.close_all()


def test_t_st_04_recover_orphaned_submissions_syncs_submission_and_chat_state(tmp_path: Path) -> None:
    """T-ST-04: recover_orphaned_submissions converts SUBMITTING -> SUBMIT_UNKNOWN and syncs chat state."""
    db_path = tmp_path / "t_st_04.sqlite3"
    store1 = SQLiteStateStore(db_path)
    try:
        chat_id, _token, _cv, draft = _prepare_draft_ready_chat(store1)
        sub = store1.acquire_submission_lock(chat_id, draft, "idem-orphan", "corr-orphan")
        assert sub.status == SubmissionStatus.SUBMITTING
    finally:
        store1.close_all()

    store2 = SQLiteStateStore(db_path)
    try:
        recovered = store2.recover_orphaned_submissions()
        assert recovered == 1

        session = store2.get_chat_session(chat_id)
        assert session is not None
        assert session.state == SessionState.SUBMIT_UNKNOWN

        subs = store2.list_submissions_for_chat(chat_id)
        assert len(subs) == 1
        assert subs[0].status == SubmissionStatus.SUBMIT_UNKNOWN
        assert subs[0].recovered_on_startup is True
        assert subs[0].error_code == "PROCESS_CRASH_DURING_SUBMIT"

        # Calling finalize with the old lease after crash recovery must fail fenced.
        with pytest.raises(LeaseFencingError):
            store2.finalize_submission(
                sub.submission_id,
                lease_generation=sub.lease_generation,
                status=SubmissionStatus.SUBMITTED,
                external_ticket_id="TKT-9999",
                http_status=201,
            )

        # Second recovery pass is idempotent and recovers 0 rows.
        assert store2.recover_orphaned_submissions() == 0
    finally:
        store2.close_all()


def test_t_st_05_retry_blocked_after_submit_unknown_or_submitted(tmp_path: Path) -> None:
    """T-ST-05: Partial unique index blocks retry after SUBMIT_UNKNOWN and after SUBMITTED."""
    db_path = tmp_path / "t_st_05.sqlite3"
    store = SQLiteStateStore(db_path)
    try:
        # Case A: SUBMIT_UNKNOWN blocks retry.
        chat_u, _tu, _cvu, draft_u = _prepare_draft_ready_chat(
            store, vehicle_id="V-UNK", session_id="S-UNK", draft_id="draft-unk"
        )
        sub_u = store.acquire_submission_lock(chat_u, draft_u, "idem-u1", "corr-u1")
        store.finalize_submission(
            sub_u.submission_id,
            lease_generation=sub_u.lease_generation,
            status=SubmissionStatus.SUBMIT_UNKNOWN,
            error_code="TOIR_OUTCOME_UNKNOWN",
        )
        with pytest.raises(SubmissionConflictError) as exc_u:
            store.acquire_submission_lock(chat_u, draft_u, "idem-u2", "corr-u2")
        assert exc_u.value.code == "SUBMISSION_OUTCOME_UNKNOWN"
        assert exc_u.value.existing_status == SubmissionStatus.SUBMIT_UNKNOWN
        assert isinstance(exc_u.value.__cause__, sqlite3.IntegrityError)

        # Case B: SUBMITTED blocks retry.
        chat_s, _ts, _cvs, draft_s = _prepare_draft_ready_chat(
            store, vehicle_id="V-SUB", session_id="S-SUB", draft_id="draft-sub"
        )
        sub_s = store.acquire_submission_lock(chat_s, draft_s, "idem-s1", "corr-s1")
        store.finalize_submission(
            sub_s.submission_id,
            lease_generation=sub_s.lease_generation,
            status=SubmissionStatus.SUBMITTED,
            external_ticket_id="TKT-0001",
            http_status=201,
        )
        with pytest.raises(SubmissionConflictError) as exc_s:
            store.acquire_submission_lock(chat_s, draft_s, "idem-s2", "corr-s2")
        assert exc_s.value.code == "DUPLICATE_SUBMISSION"
        assert exc_s.value.existing_status == SubmissionStatus.SUBMITTED
        assert isinstance(exc_s.value.__cause__, sqlite3.IntegrityError)
    finally:
        store.close_all()


def test_t_st_06_trigger_blocks_delete_from_ticket_submissions(tmp_path: Path) -> None:
    """T-ST-06: trg_submissions_no_delete enforces append-only audit protection on ticket_submissions."""
    db_path = tmp_path / "t_st_06.sqlite3"
    store = SQLiteStateStore(db_path)
    try:
        chat_id, _t, _cv, draft = _prepare_draft_ready_chat(store)
        sub = store.acquire_submission_lock(chat_id, draft, "idem-nodel", "corr-nodel")

        conn = sqlite3.connect(str(db_path), isolation_level=None)
        try:
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                conn.execute(
                    "DELETE FROM ticket_submissions WHERE submission_id = ?",
                    (sub.submission_id,),
                )
        finally:
            conn.close()
    finally:
        store.close_all()


def test_t_st_07_lossless_draft_hydration_and_nullable_llm_attempts(tmp_path: Path) -> None:
    """T-ST-07: Full draft_json preserves prohibition/rationale/quotes/hashes; llm_attempts preserves SQL NULL."""
    db_path = tmp_path / "t_st_07.sqlite3"
    prohib_ref = _make_reference(
        manual_index=5,
        pdf_page=91,
        chunk_id="chunk-g4-p91-prohib",
        verbatim_quote="Эксплуатация автомобиля с неисправной системой смазки запрещена.",
    )
    op_ref = _make_reference(
        manual_index=5,
        pdf_page=88,
        chunk_id="chunk-g4-p88-check",
        verbatim_quote="На остановленном двигателе проверить давление масла механическим манометром.",
    )
    ml = _make_ml_diagnosis(vehicle_id="G4-VEH-1", session_id="S-0077", anomaly_type="F02")

    store1 = SQLiteStateStore(db_path)
    try:
        chat_id, _t, cv, saved = _prepare_draft_ready_chat(
            store1,
            vehicle_id="G4-VEH-1",
            session_id="S-0077",
            engine_model="ЗМЗ-40905.10",
            draft_id="draft-prohib",
            reference=op_ref,
            prohibition_reference=prohib_ref,
            ml_diagnosis=ml,
        )

        unknown_attempt = AttemptRecord(
            attempt_id="att-unknown-1",
            chat_id=chat_id,
            scenario_id="SCEN-NULL",
            correlation_id="corr-null",
            step_kind="answer_generation",
            provider="openai_compat",
            model="local-model",
            prompt_tokens=None,
            completion_tokens=None,
            embedding_tokens=None,
            llm_cost_usd=None,
            embedding_cost_usd=None,
            usage_source="unknown_missing",
            accounting_complete=False,
            latency_ms=340,
            succeeded=True,
            created_at="2026-11-20T09:00:00Z",
        )
        lexical_attempt = AttemptRecord(
            attempt_id="att-lexical-1",
            chat_id=chat_id,
            scenario_id="SCEN-NULL",
            correlation_id="corr-lex",
            step_kind="rag_search",
            provider="local_bm25",
            model="bm25_plus",
            prompt_tokens=None,
            completion_tokens=None,
            embedding_tokens=0,
            llm_cost_usd=None,
            embedding_cost_usd=0.0,
            usage_source="lexical_zero",
            accounting_complete=True,
            latency_ms=14,
            succeeded=True,
            created_at="2026-11-20T09:00:01Z",
        )
        store1.record_attempt(unknown_attempt)
        store1.record_attempt(lexical_attempt)
    finally:
        store1.close_all()

    store2 = SQLiteStateStore(db_path)
    try:
        loaded = store2.load_draft(chat_id, saved.draft_id)
        assert loaded is not None
        assert loaded == saved
        assert loaded.context_version == cv
        assert loaded.version_hash == saved.version_hash
        assert loaded.urgency_rationale.explicit_dispatch_prohibition is True
        assert loaded.urgency_rationale.prohibition_reference == prohib_ref
        assert loaded.urgency_rationale.prohibition_reference is not None
        assert loaded.urgency_rationale.prohibition_reference.verbatim_quote == prohib_ref.verbatim_quote
        assert loaded.references[0].verbatim_quote == op_ref.verbatim_quote

        attempts = store2.list_attempts(scenario_id="SCEN-NULL")
        assert len(attempts) == 2
        unk = attempts[0]
        assert unk.prompt_tokens is None
        assert unk.completion_tokens is None
        assert unk.embedding_tokens is None
        assert unk.llm_cost_usd is None
        assert unk.embedding_cost_usd is None
        assert unk.usage_source == "unknown_missing"
        assert unk.accounting_complete is False

        lex = attempts[1]
        assert lex.prompt_tokens is None
        assert lex.completion_tokens is None
        assert lex.embedding_tokens == 0
        assert lex.llm_cost_usd is None
        assert lex.embedding_cost_usd == 0.0
        assert lex.usage_source == "lexical_zero"

        # Confirm raw SQLite columns store NULL (not 0 / 0.0).
        conn = sqlite3.connect(str(db_path), isolation_level=None)
        try:
            raw_row = conn.execute(
                """
                SELECT prompt_tokens, completion_tokens, embedding_tokens, llm_cost_usd, embedding_cost_usd
                FROM llm_attempts WHERE attempt_id = 'att-unknown-1'
                """
            ).fetchone()
            assert raw_row == (None, None, None, None, None)
        finally:
            conn.close()
    finally:
        store2.close_all()


def test_t_st_08_eight_thread_begin_immediate_race_and_windows_unlink(tmp_path: Path) -> None:
    """T-ST-08: 8-thread BEGIN IMMEDIATE race yields 1 acquired / 7 conflicts / 0 OperationalError and clean unlink."""
    db_path = tmp_path / "t_st_08.sqlite3"
    store = SQLiteStateStore(db_path)
    try:
        workers = 8
        entries: list[tuple[str, TicketDraft]] = []
        for idx in range(workers):
            cid, _tok, _cv, draft = _prepare_draft_ready_chat(
                store,
                vehicle_id="RACE-VEH",
                session_id="RACE-S-01",
                draft_id=f"draft-race-{idx}",
            )
            entries.append((cid, draft))

        barrier = threading.Barrier(workers)
        acquired: list[str] = []
        conflicts: list[SubmissionConflictError] = []
        operational_errors: list[sqlite3.OperationalError] = []
        unexpected_errors: list[Exception] = []
        result_lock = threading.Lock()

        def _worker(idx: int) -> None:
            cid, draft = entries[idx]
            try:
                barrier.wait(timeout=5.0)
                rec = store.acquire_submission_lock(cid, draft, f"idem-race-{idx}", f"corr-race-{idx}")
                with result_lock:
                    acquired.append(rec.submission_id)
            except SubmissionConflictError as exc:
                with result_lock:
                    conflicts.append(exc)
            except sqlite3.OperationalError as exc:
                with result_lock:
                    operational_errors.append(exc)
            except Exception as exc:
                with result_lock:
                    unexpected_errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive()

        assert unexpected_errors == []
        assert operational_errors == []
        assert len(acquired) == 1
        assert len(conflicts) == 7
    finally:
        store.close_all()

    # After close_all(), Windows file handles must be released so unlink succeeds cleanly.
    db_path.unlink()
    assert not db_path.exists()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            sidecar.unlink()
        assert not sidecar.exists()


def test_t_st_09_duplicate_external_ticket_id_allowed_after_mock_restart(tmp_path: Path) -> None:
    """T-ST-09: Duplicate external_ticket_id ('TKT-0001') succeeds cleanly across distinct sessions."""
    db_path = tmp_path / "t_st_09.sqlite3"
    store = SQLiteStateStore(db_path)
    try:
        cid1, _t1, _cv1, draft1 = _prepare_draft_ready_chat(
            store, vehicle_id="VEH-A", session_id="S-001", draft_id="draft-1"
        )
        cid2, _t2, _cv2, draft2 = _prepare_draft_ready_chat(
            store, vehicle_id="VEH-A", session_id="S-002", draft_id="draft-2"
        )

        sub1 = store.acquire_submission_lock(cid1, draft1, "idem-1", "corr-1")
        fin1 = store.finalize_submission(
            sub1.submission_id,
            lease_generation=sub1.lease_generation,
            status=SubmissionStatus.SUBMITTED,
            external_ticket_id="TKT-0001",
            http_status=201,
        )
        sub2 = store.acquire_submission_lock(cid2, draft2, "idem-2", "corr-2")
        fin2 = store.finalize_submission(
            sub2.submission_id,
            lease_generation=sub2.lease_generation,
            status=SubmissionStatus.SUBMITTED,
            external_ticket_id="TKT-0001",
            http_status=201,
        )
        assert fin1.external_ticket_id == "TKT-0001"
        assert fin2.external_ticket_id == "TKT-0001"

        submitted = store.list_submitted_tickets_for_vehicle("VEH-A")
        assert len(submitted) == 2
        assert [s.external_ticket_id for s in submitted] == ["TKT-0001", "TKT-0001"]
    finally:
        store.close_all()


def test_t_st_10_immutability_monotonic_triggers_and_patch_or_second_draft_bypass_block(
    tmp_path: Path,
) -> None:
    """T-ST-10: Terminal immutability, monotonic triggers, CHECK(draft_version>=1), and bypass blocks."""
    db_path = tmp_path / "t_st_10.sqlite3"
    store = SQLiteStateStore(db_path)
    try:
        # 1. Submitted row immutability + monotonic version/cv triggers + CHECK(draft_version >= 1).
        cid1, _t1, _cv1, draft1 = _prepare_draft_ready_chat(
            store, vehicle_id="VEH-IMM", session_id="S-IMM-1", draft_id="draft-imm-1"
        )
        patched_v2 = store.patch_draft(
            cid1,
            draft1.draft_id,
            expected_version=1,
            expected_version_hash=draft1.version_hash,
            patched=draft1.model_copy(update={"conclusion": "Уточнённая формулировка дефектовки."}),
        )
        assert patched_v2.draft_version == 2

        sub1 = store.acquire_submission_lock(cid1, patched_v2, "idem-imm-1", "corr-imm-1")
        store.finalize_submission(
            sub1.submission_id,
            lease_generation=sub1.lease_generation,
            status=SubmissionStatus.SUBMITTED,
            external_ticket_id="TKT-0001",
            http_status=201,
        )

        conn = sqlite3.connect(str(db_path), isolation_level=None)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with pytest.raises(sqlite3.IntegrityError, match="submitted_ledger_immutable"):
                conn.execute(
                    "UPDATE ticket_submissions SET status = 'SUBMIT_FAILED' WHERE submission_id = ?",
                    (sub1.submission_id,),
                )
            with pytest.raises(sqlite3.IntegrityError, match="monotonic_context_version_violation"):
                conn.execute(
                    "UPDATE chat_sessions SET context_version = 1 WHERE chat_id = ?",
                    (cid1,),
                )
            with pytest.raises(sqlite3.IntegrityError, match="monotonic_draft_version_violation"):
                conn.execute(
                    "UPDATE ticket_drafts SET draft_version = 1 WHERE draft_id = ?",
                    (draft1.draft_id,),
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO ticket_drafts (
                        draft_id, chat_id, vehicle_id, session_id, context_version,
                        anomaly_type, draft_version, version_hash, urgency,
                        can_submit, requires_ack, inspection_acknowledged,
                        human_edited, draft_json, created_at, updated_at
                    )
                    VALUES (
                        'draft-zero', ?, 'VEH-IMM', 'S-IMM-1', 2, 'F08', 0, ?, 'medium',
                        1, 0, 0, 0, '{}', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z'
                    )
                    """,
                    (cid1, "a" * 64),
                )
        finally:
            conn.close()

        # 2. Bypass attempt via PATCH v2 -> v3 after SUBMITTED raises IntegrityError via partial unique index.
        patched_v3 = store.patch_draft(
            cid1,
            draft1.draft_id,
            expected_version=2,
            expected_version_hash=patched_v2.version_hash,
            patched=patched_v2.model_copy(update={"conclusion": "Попытка повторной заявки после отправки."}),
        )
        assert patched_v3.draft_version == 3
        with pytest.raises(SubmissionConflictError) as exc_after_sub:
            store.acquire_submission_lock(cid1, patched_v3, "idem-imm-patch-bypass", "corr-bypass-1")
        assert exc_after_sub.value.code == "DUPLICATE_SUBMISSION"
        assert isinstance(exc_after_sub.value.__cause__, sqlite3.IntegrityError)

        # 3. Bypass attempt via 2nd draft_id on same (vehicle_id, session_id) after SUBMIT_UNKNOWN.
        cid2, _t2, _cv2, draft2 = _prepare_draft_ready_chat(
            store, vehicle_id="VEH-UNK2", session_id="S-UNK-2", draft_id="draft-unk-a"
        )
        sub_unk = store.acquire_submission_lock(cid2, draft2, "idem-unk-a", "corr-unk-a")
        store.finalize_submission(
            sub_unk.submission_id,
            lease_generation=sub_unk.lease_generation,
            status=SubmissionStatus.SUBMIT_UNKNOWN,
            error_code="TOIR_OUTCOME_UNKNOWN",
        )
        cid3, _t3, _cv3, draft3 = _prepare_draft_ready_chat(
            store, vehicle_id="VEH-UNK2", session_id="S-UNK-2", draft_id="draft-unk-b"
        )
        with pytest.raises(SubmissionConflictError) as exc_second_draft:
            store.acquire_submission_lock(cid3, draft3, "idem-unk-b", "corr-unk-b")
        assert exc_second_draft.value.code == "SUBMISSION_OUTCOME_UNKNOWN"
        assert isinstance(exc_second_draft.value.__cause__, sqlite3.IntegrityError)

        # Confirm direct SQL insert for second draft_id also raises raw IntegrityError.
        conn = sqlite3.connect(str(db_path), isolation_level=None)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO ticket_submissions (
                        submission_id, chat_id, draft_id, draft_version, version_hash,
                        vehicle_id, session_id, idempotency_key, lease_generation,
                        status, payload_json, correlation_id, created_at, updated_at
                    )
                    VALUES (
                        'sub-raw-bypass', ?, ?, 1, ?, 'VEH-UNK2', 'S-UNK-2',
                        'idem-raw-bypass', 2, 'SUBMITTING', '{}', 'corr-raw',
                        '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z'
                    )
                    """,
                    (cid3, draft3.draft_id, draft3.version_hash),
                )
        finally:
            conn.close()
    finally:
        store.close_all()


def test_t_st_11_proof_persistence_full_evidence_hydration_cas_ack_reset_and_stale_rejection(
    tmp_path: Path,
) -> None:
    """T-ST-11: Lossless proof & full-evidence round-trip across restart, CAS, ACK reset, and stale rejection."""
    db_path = tmp_path / "t_st_11.sqlite3"
    ref_op = _make_reference(
        manual_index=0,
        pdf_page=31,
        chunk_id="chunk-g1-op-p31",
        index_version="idx-2026.11-v1",
        verbatim_quote="Регулировку зазоров клапанов производить менее чем через 15 минут после остановки двигателя.",
    )
    ref_rep = _make_reference(
        manual_index=1,
        pdf_page=269,
        chunk_id="chunk-g1-rep-p269",
        index_version="idx-2026.11-v1",
        verbatim_quote="Проверку зазоров клапанов выполнять не ранее чем через 15 мин после остановки двигателя.",
    )
    conflict = SourceConflict(
        conflict_kind="condition_polarity",
        topic="Интервал ожидания после остановки двигателя перед регулировкой клапанов",
        source_a=ref_op,
        claim_a="менее чем через 15 минут после остановки",
        source_b=ref_rep,
        claim_b="не ранее чем через 15 мин после остановки",
        conservative_guidance="Проводить проверку на холодном двигателе и уточнить регламент у специалиста.",
    )
    ml = _make_ml_diagnosis(vehicle_id="O658MX98", session_id="S-0061", anomaly_type="F01")

    store1 = SQLiteStateStore(db_path)
    try:
        chat_id, _tok, cv, draft_v1 = _prepare_draft_ready_chat(
            store1,
            vehicle_id="O658MX98",
            session_id="S-0061",
            engine_model="ЯМЗ-236М2",
            draft_id="draft-proof-1",
            requires_ack=True,
            inspection_acknowledged=False,
            reference=ref_op,
            ml_diagnosis=ml,
        )
        other_chat, _other_tok = store1.create_chat_session()

        sections = StructuredDiagnosticSections(
            observations=["Зафиксировано акустическое отклонение F01."],
            engineering_hypotheses=["Вероятно нарушение регулировки зазоров клапанного механизма."],
            manual_checks=draft_v1.operation_evidence,
            manual_repair_actions=[],
            citations=[ref_op],
            limitations=["Обнаружено расхождение между руководствами по времени ожидания."],
            source_conflicts=[conflict],
            evidence_gap=None,
        )
        msg = store1.append_message(
            chat_id,
            ChatMessage(
                message_id=0,
                chat_id=chat_id,
                context_version=cv,
                role="assistant",
                content="Приведены оба источника по зазорам клапанов.",
                sections=sections,
                cited_pages=[(ref_op.document_id, ref_op.pdf_page)],
                correlation_id="corr-proof-1",
                created_at="2026-11-20T09:00:00Z",
            ),
        )
        assert msg.message_id >= 1

        # ACK-only patch flips inspection_acknowledged to True without clearing it.
        draft_v2_acked = store1.patch_draft(
            chat_id,
            draft_v1.draft_id,
            expected_version=1,
            expected_version_hash=draft_v1.version_hash,
            patched=draft_v1.model_copy(update={"inspection_acknowledged": True}),
        )
        assert draft_v2_acked.draft_version == 2
        assert draft_v2_acked.inspection_acknowledged is True
        assert draft_v2_acked.version_hash != draft_v1.version_hash

        # Stale CAS version or hash must fail cleanly.
        with pytest.raises(DraftVersionConflictError):
            store1.patch_draft(
                chat_id,
                draft_v1.draft_id,
                expected_version=1,
                expected_version_hash=draft_v1.version_hash,
                patched=draft_v1.model_copy(update={"conclusion": "Конфликтная правка."}),
            )
        with pytest.raises(DraftVersionConflictError):
            store1.patch_draft(
                chat_id,
                draft_v1.draft_id,
                expected_version=2,
                expected_version_hash="f" * 64,
                patched=draft_v2_acked.model_copy(update={"conclusion": "Конфликтный хеш."}),
            )

        # Content-changing patch MUST reset inspection_acknowledged back to False even if caller passes True.
        draft_v3_edited = store1.patch_draft(
            chat_id,
            draft_v1.draft_id,
            expected_version=2,
            expected_version_hash=draft_v2_acked.version_hash,
            patched=draft_v2_acked.model_copy(
                update={
                    "conclusion": "Скорректированный вывод механика после первичного осмотра.",
                    "inspection_acknowledged": True,
                }
            ),
        )
        assert draft_v3_edited.draft_version == 3
        assert draft_v3_edited.human_edited is True
        assert draft_v3_edited.inspection_acknowledged is False
        assert draft_v3_edited.verify_version_hash() is True
    finally:
        store1.close_all()

    # Restart SQLite store and verify lossless hydration of proofs, ml_fact_hash, and both conflict references.
    store2 = SQLiteStateStore(db_path)
    try:
        hydrated = store2.load_draft(chat_id, draft_v1.draft_id)
        assert hydrated is not None
        assert hydrated == draft_v3_edited
        assert hydrated.ml_fact_hash == compute_ml_fact_hash(ml)
        assert len(hydrated.operation_evidence) == 1
        assert hydrated.operation_evidence[0].references == [ref_op]
        assert hydrated.operation_evidence[0].required_conditions == ["двигатель остановлен"]

        # Full session citation set includes BOTH sides of the dual-source conflict (never one-sided subset).
        session_citations = store2.list_session_citations(chat_id, context_version=cv)
        assert ref_op in session_citations
        assert ref_rep in session_citations
        assert store2.is_page_cited_in_chat(chat_id, ref_op.document_id, ref_op.pdf_page) is True
        assert store2.is_page_cited_in_chat(chat_id, ref_rep.document_id, ref_rep.pdf_page) is True
        assert store2.is_page_cited_in_chat(chat_id, ref_op.document_id, 99) is False
        assert store2.is_page_cited_in_chat(other_chat.chat_id, ref_op.document_id, ref_op.pdf_page) is False

        # Boundary freshness checks pass for matching context/ML/index and reject stale values fail-closed.
        verified = store2.verify_draft_for_boundary(
            chat_id,
            draft_v1.draft_id,
            expected_context_version=cv,
            expected_ml=ml,
            expected_index_version="idx-2026.11-v1",
        )
        assert verified == draft_v3_edited

        with pytest.raises(StaleDraftError, match="index_version"):
            store2.verify_draft_for_boundary(
                chat_id,
                draft_v1.draft_id,
                expected_index_version="idx-2026.12-v2",
            )

        changed_ml = _make_ml_diagnosis(
            vehicle_id="O658MX98",
            session_id="S-0061",
            anomaly_type="F01",
            anomaly_score=0.91,
        )
        with pytest.raises(StaleDraftError, match="ml_fact_hash"):
            store2.verify_draft_for_boundary(
                chat_id,
                draft_v1.draft_id,
                expected_ml=changed_ml,
            )

        # Context switch invalidates stale draft & stale message appends cleanly.
        switched = store2.transition_state(
            chat_id,
            SessionState.SELECTED,
            expected_context_version=cv,
            increment_context=True,
            vehicle_id="M333YK47",
            session_id="S-0005",
            engine_model="ЯМЗ-536",
        )
        assert switched.context_version == cv + 1
        assert switched.active_draft_id is None
        assert store2.load_session_diagnosis(chat_id) is None

        with pytest.raises(ContextVersionConflictError):
            store2.verify_draft_for_boundary(chat_id, draft_v1.draft_id)
        with pytest.raises(ContextVersionConflictError):
            store2.acquire_submission_lock(chat_id, draft_v3_edited, "idem-stale-cv", "corr-stale-cv")
        with pytest.raises(ContextVersionConflictError):
            store2.append_message(
                chat_id,
                ChatMessage(
                    message_id=0,
                    chat_id=chat_id,
                    context_version=cv,
                    role="assistant",
                    content="Устаревший ответ",
                    correlation_id="corr-stale-msg",
                    created_at="2026-11-20T09:05:00Z",
                ),
            )

        # Tampered draft_json on disk is rejected instead of silently trusted.
        conn = sqlite3.connect(str(db_path), isolation_level=None)
        try:
            corrupted = json.loads(draft_v3_edited.model_dump_json())
            corrupted["conclusion"] = "Подменённый текст без обновления хеша."
            conn.execute(
                "UPDATE ticket_drafts SET draft_json = ? WHERE draft_id = ?",
                (json.dumps(corrupted, ensure_ascii=False), draft_v1.draft_id),
            )
        finally:
            conn.close()
        with pytest.raises(StaleDraftError, match="integrity"):
            store2.load_draft(chat_id, draft_v1.draft_id)
    finally:
        store2.close_all()


# ---------------------------------------------------------------------------
# External Wire & Catalog Tests (T-INT-01 .. T-INT-08)
# ---------------------------------------------------------------------------


def test_t_int_01_fleet_catalog_loads_50_vehicles_with_12_null_models_and_session_order() -> None:
    """T-INT-01: FleetCatalogPort loads 50 vehicles including 12 model=None and orders sessions oldest -> newest."""
    catalog = FleetCatalog(
        REPO_ROOT / "fixtures" / "vehicles_fixture.json",
        REPO_ROOT / "fixtures" / "fault_types.json",
    )
    assert isinstance(catalog, FleetCatalogPort)

    vehicles = catalog.list_vehicles()
    assert len(vehicles) == 50
    null_model_vehicles = [v for v in vehicles if v.model is None]
    assert len(null_model_vehicles) == 12
    assert {v.engine_group for v in vehicles} == {"G1", "G2", "G3", "G4"}

    for vehicle in vehicles:
        assert catalog.get_vehicle(vehicle.vehicle_id) == vehicle
        sessions = catalog.list_sessions(vehicle.vehicle_id)
        assert len(sessions) == vehicle.session_count
        timestamps = [s.recorded_at for s in sessions]
        assert timestamps == sorted(timestamps)

    assert catalog.get_vehicle("NON-EXISTENT") is None
    assert catalog.list_sessions("NON-EXISTENT") == []

    faults = catalog.list_fault_types()
    assert len(faults) == 14
    assert [f.code for f in faults] == [f.code for f in OFFICIAL_FAULT_TYPES]
    assert catalog.get_fault_type("f08") == OFFICIAL_FAULT_TYPES[7]
    assert catalog.get_fault_type("F99") is None

    # Verify unsorted input sessions are normalized oldest -> newest so UI picks sessions[-1].
    unsorted = FleetCatalog.from_raw(
        [
            {
                "vehicle_id": "SORT-01",
                "model": None,
                "engine_model": "ЯМЗ-536",
                "sessions": [
                    {"session_id": "S-NEW", "checked_at": "2026-11-20T12:00:00+03:00", "status": "anomaly"},
                    {"session_id": "S-OLD", "checked_at": "2026-10-01T09:00:00+03:00", "status": "normal"},
                    {"session_id": "S-MID", "checked_at": "2026-10-15T10:00:00+03:00", "status": "normal"},
                ],
            }
        ]
    )
    ordered = unsorted.list_sessions("SORT-01")
    assert [s.session_id for s in ordered] == ["S-OLD", "S-MID", "S-NEW"]

    # Reject unknown engine_model fail-closed.
    with pytest.raises(FleetCatalogError, match="unsupported engine_model"):
        FleetCatalog.from_raw([{"vehicle_id": "BAD-ENG", "engine_model": "UNKNOWN-V12", "sessions": []}])

    # When external mock archive is provided via env var, also verify its 50 vehicles & 12 null models.
    with _open_optional_official_mock_root() as mock_root:
        if mock_root is not None:
            official_catalog = FleetCatalog(
                mock_root / "data" / "vehicles.json",
                mock_root / "data" / "fault_types.json",
            )
            off_vehicles = official_catalog.list_vehicles()
            assert len(off_vehicles) == 50
            assert sum(1 for v in off_vehicles if v.model is None) == 12
            assert sum(v.session_count for v in off_vehicles) == 195
            assert len(official_catalog.list_fault_types()) == 14


def test_t_int_02_ml_client_handles_check_failed_nulls_and_404() -> None:
    """T-INT-02: MLClientPort preserves nulls on P456AT178/S-0003 (check_failed) and maps 404 on P456AT178/S-0004."""

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "service": "mock-ml"})
        assert request.method == "POST"
        assert request.url.path == "/diagnose"
        body = json.loads(request.content.decode("utf-8"))
        pair = (body["vehicle_id"], body["session_id"])
        if pair == ("P456AT178", "S-0003"):
            return httpx.Response(
                200,
                json={
                    "vehicle_id": "P456AT178",
                    "session_id": "S-0003",
                    "status": "check_failed",
                    "anomaly_type": None,
                    "anomaly_title": None,
                    "anomaly_score": None,
                    "confidence": None,
                    "signal_quality": "bad",
                    "description": "Запись отбракована: перегрузка микрофона",
                    "model_version": "mock-v1",
                },
            )
        if pair == ("P456AT178", "S-0004"):
            return httpx.Response(404, json={"detail": "session_id not found for this vehicle_id"})
        if pair == ("MISMATCH", "S-BAD"):
            return httpx.Response(
                200,
                json={
                    "vehicle_id": "OTHER",
                    "session_id": "S-BAD",
                    "status": "normal",
                    "anomaly_type": None,
                    "anomaly_title": None,
                    "anomaly_score": 0.1,
                    "confidence": 0.9,
                    "signal_quality": "good",
                    "description": "ok",
                    "model_version": "mock-v1",
                },
            )
        return httpx.Response(404, json={"detail": "not found"})

    with MLClient(base_url="http://127.0.0.1:8001", transport=httpx.MockTransport(_handler)) as client:
        assert isinstance(client, MLClientPort)
        assert client.health_check() is True

        diag = client.diagnose("P456AT178", "S-0003")
        assert diag.vehicle_id == "P456AT178"
        assert diag.session_id == "S-0003"
        assert diag.status == "check_failed"
        assert diag.signal_quality == "bad"
        assert diag.anomaly_type is None
        assert diag.anomaly_title is None
        assert diag.anomaly_score is None
        assert diag.confidence is None

        with pytest.raises(MLNotFoundError) as exc_404:
            client.diagnose("P456AT178", "S-0004")
        assert exc_404.value.http_status == 404
        assert exc_404.value.vehicle_id == "P456AT178"
        assert exc_404.value.session_id == "S-0004"

        with pytest.raises(MLContractError, match="vehicle_id mismatch"):
            client.diagnose("MISMATCH", "S-BAD")

        cancel = threading.Event()
        cancel.set()
        with pytest.raises(MLRequestCancelledError):
            client.diagnose("P456AT178", "S-0003", cancel_event=cancel)


def test_t_int_03_ml_client_all_fixture_and_195_official_mock_sessions() -> None:
    """T-INT-03: MLClientPort.diagnose succeeds across synthetic fixture sessions and all 195 mock archive pairs."""
    raw_fixture = json.loads((REPO_ROOT / "fixtures" / "vehicles_fixture.json").read_text(encoding="utf-8"))
    fixture_sessions: dict[tuple[str, str], dict[str, Any]] = {}
    for vehicle in raw_fixture["vehicles"]:
        for session in vehicle["sessions"]:
            fixture_sessions[(vehicle["vehicle_id"], session["session_id"])] = {
                "vehicle_id": session["vehicle_id"],
                "session_id": session["session_id"],
                "status": session["status"],
                "anomaly_type": session["anomaly_type"],
                "anomaly_title": session["anomaly_title"],
                "anomaly_score": session["anomaly_score"],
                "confidence": session["confidence"],
                "signal_quality": session["signal_quality"],
                "description": session["description"],
                "model_version": session["model_version"],
            }

    def _fixture_ml_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content.decode("utf-8"))
        item = fixture_sessions.get((body["vehicle_id"], body["session_id"]))
        if item is None:
            return httpx.Response(404, json={"detail": "not found"})
        return httpx.Response(200, json=item)

    with MLClient(base_url="http://127.0.0.1:8001", transport=httpx.MockTransport(_fixture_ml_handler)) as client:
        assert len(fixture_sessions) >= 150
        for vid, sid in fixture_sessions:
            res = client.diagnose(vid, sid)
            assert res.vehicle_id == vid
            assert res.session_id == sid
            if res.status == "check_failed":
                assert res.anomaly_score is None
                assert res.confidence is None
                assert res.anomaly_type is None

    # Full 195-session external mock archive harness when archive is mounted read-only.
    with _open_optional_official_mock_root() as mock_root:
        if mock_root is not None:
            ml_app, _toir_app = _load_official_mock_apps(mock_root)
            official_catalog = FleetCatalog(
                mock_root / "data" / "vehicles.json",
                mock_root / "data" / "fault_types.json",
            )
            from fastapi.testclient import TestClient

            asgi_client = TestClient(ml_app)

            def _asgi_bridge(request: httpx.Request) -> httpx.Response:
                resp = asgi_client.request(
                    request.method,
                    request.url.path,
                    content=request.content,
                    headers=dict(request.headers),
                )
                return httpx.Response(resp.status_code, content=resp.content, headers=dict(resp.headers))

            with MLClient(base_url="http://127.0.0.1:8001", transport=httpx.MockTransport(_asgi_bridge)) as ml_client:
                assert ml_client.health_check() is True
                status_counts: dict[str, int] = {"normal": 0, "anomaly": 0, "check_failed": 0}
                total = 0
                for vehicle in official_catalog.list_vehicles():
                    for session in official_catalog.list_sessions(vehicle.vehicle_id):
                        diag = ml_client.diagnose(vehicle.vehicle_id, session.session_id)
                        total += 1
                        status_counts[diag.status] += 1
                        if diag.status == "check_failed":
                            assert diag.anomaly_type is None
                            assert diag.anomaly_title is None
                            assert diag.anomaly_score is None
                            assert diag.confidence is None
                        elif diag.status == "anomaly":
                            assert diag.anomaly_type is not None
                            assert diag.anomaly_score is not None
                            assert diag.confidence is not None
                assert total == 195
                assert status_counts == {"normal": 111, "anomaly": 69, "check_failed": 15}

                # Confirm real 404 pair on official mock app.
                with pytest.raises(MLNotFoundError):
                    ml_client.diagnose("P456AT178", "S-0004")


def test_t_int_04_toir_client_creates_ticket_on_exact_eight_field_payload(
    sample_ticket_draft: TicketDraft,
) -> None:
    """T-INT-04: TOiRClientPort.create_ticket returns 201 TKT-0001 on exact 8-field payload with zero internal leaks."""
    captured_bodies: list[dict[str, Any]] = []

    def _toir_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "service": "mock-toir"})
        assert request.method == "POST"
        assert request.url.path == "/tickets"
        parsed = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(parsed)
        return httpx.Response(201, json={"ticket_id": "TKT-0001", "status": "created"})

    with TOiRClient(base_url="http://127.0.0.1:8002", transport=httpx.MockTransport(_toir_handler)) as client:
        assert isinstance(client, TOiRClientPort)
        assert client.health_check() is True

        payload = sample_ticket_draft.to_toir_payload()
        resp = client.create_ticket(payload)
        assert resp.ticket_id == "TKT-0001"
        assert resp.status == "created"
        assert len(captured_bodies) == 1
        assert set(captured_bodies[0].keys()) == TOIR_WIRE_ALLOWED_KEYS
        assert set(captured_bodies[0]["references"][0].keys()) == TOIR_REFERENCE_WIRE_ALLOWED_KEYS

        # Internal proof/state fields are rejected before any HTTP request is dispatched.
        leaked = {**payload, "ml_fact_hash": sample_ticket_draft.ml_fact_hash}
        with pytest.raises(TOiRPayloadValidationError):
            client.create_ticket(leaked)
        assert len(captured_bodies) == 1

        cancel = threading.Event()
        cancel.set()
        with pytest.raises(TOiRRequestCancelledError):
            client.create_ticket(payload, cancel_event=cancel)
        assert len(captured_bodies) == 1


def test_t_int_05_toir_client_maps_418_legacy_and_422_empty_operations(
    sample_ticket_draft: TicketDraft,
) -> None:
    """T-INT-05: Legacy schema payload returns 418 and empty operations returns 422 via TOiRRejectedError."""
    legacy_payload = {
        "vehicle_id": "M333YK47",
        "session_id": "S-0005",
        "fault_id": "F08",
        "diagnosis": "Старый формат заявки",
        "priority": "medium",
        "works": ["Проверить форсунки"],
        "parts": [],
        "source_pages": [37],
    }
    empty_ops_payload = {**sample_ticket_draft.to_toir_payload(), "operations": []}

    def _local_toir_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        legacy_keys = [k for k in ("fault_id", "diagnosis", "priority", "works", "parts", "source_pages") if k in body]
        if legacy_keys:
            return httpx.Response(418, json={"detail": "legacy schema", "legacy_fields": legacy_keys})
        if not body.get("operations"):
            return httpx.Response(422, json={"detail": "operations must not be empty"})
        return httpx.Response(201, json={"ticket_id": "TKT-0001", "status": "created"})

    with TOiRClient(base_url="http://127.0.0.1:8002", transport=httpx.MockTransport(_local_toir_handler)) as client:
        with pytest.raises(TOiRRejectedError) as exc_418:
            client.create_ticket(legacy_payload)
        assert exc_418.value.http_status == 418
        assert "fault_id" in exc_418.value.legacy_fields

        with pytest.raises(TOiRRejectedError) as exc_422:
            client.create_ticket(empty_ops_payload)
        assert exc_422.value.http_status == 422

    # Also verify directly against the real mock TOiR app when archive is present.
    with _open_optional_official_mock_root() as mock_root:
        if mock_root is not None:
            _ml_app, toir_app = _load_official_mock_apps(mock_root)
            from fastapi.testclient import TestClient

            asgi_client = TestClient(toir_app)

            def _asgi_bridge(request: httpx.Request) -> httpx.Response:
                resp = asgi_client.request(
                    request.method,
                    request.url.path,
                    content=request.content,
                    headers=dict(request.headers),
                )
                return httpx.Response(resp.status_code, content=resp.content, headers=dict(resp.headers))

            with TOiRClient(
                base_url="http://127.0.0.1:8002",
                transport=httpx.MockTransport(_asgi_bridge),
            ) as off_client:
                resp_ok = off_client.create_ticket(sample_ticket_draft.to_toir_payload())
                assert resp_ok.ticket_id == "TKT-0001"
                assert resp_ok.status == "created"

                with pytest.raises(TOiRRejectedError) as off_418:
                    off_client.create_ticket(legacy_payload)
                assert off_418.value.http_status == 418

                with pytest.raises(TOiRRejectedError) as off_422:
                    off_client.create_ticket(empty_ops_payload)
                assert off_422.value.http_status == 422


def test_t_int_06_toir_unknown_vehicle_404_and_get_tickets_405(
    sample_ticket_draft: TicketDraft,
) -> None:
    """T-INT-06: Unknown vehicle_id returns 404 and GET /tickets returns 405 Method Not Allowed."""
    unknown_payload = {**sample_ticket_draft.to_toir_payload(), "vehicle_id": "UNKNOWN-999"}

    class _ToirHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/tickets":
                self.send_response(405)
                self.send_header("Allow", "POST")
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"detail":"Method Not Allowed"}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if body.get("vehicle_id") == "UNKNOWN-999":
                raw = b'{"detail":"vehicle_id not found"}'
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            raw = b'{"ticket_id":"TKT-0001","status":"created"}'
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return

    with _LoopbackHTTPServer(_ToirHandler) as srv:
        with TOiRClient(base_url=srv.base_url, timeout_seconds=5.0) as client:
            with pytest.raises(TOiRRejectedError) as exc_404:
                client.create_ticket(unknown_payload)
            assert exc_404.value.http_status == 404

            get_resp = client.client.get("/tickets")
            assert get_resp.status_code == 405

    with _open_optional_official_mock_root() as mock_root:
        if mock_root is not None:
            _ml_app, toir_app = _load_official_mock_apps(mock_root)
            from fastapi.testclient import TestClient

            asgi_client = TestClient(toir_app)
            assert asgi_client.get("/tickets").status_code == 405

            def _asgi_bridge(request: httpx.Request) -> httpx.Response:
                resp = asgi_client.request(
                    request.method,
                    request.url.path,
                    content=request.content,
                    headers=dict(request.headers),
                )
                return httpx.Response(resp.status_code, content=resp.content, headers=dict(resp.headers))

            with TOiRClient(
                base_url="http://127.0.0.1:8002",
                transport=httpx.MockTransport(_asgi_bridge),
            ) as off_client:
                with pytest.raises(TOiRRejectedError) as off_404:
                    off_client.create_ticket(unknown_payload)
                assert off_404.value.http_status == 404


def test_t_int_07_clients_enforce_trust_env_false_and_follow_redirects_false(
    monkeypatch: pytest.MonkeyPatch,
    sample_ticket_draft: TicketDraft,
) -> None:
    """T-INT-07: MLClient and TOiRClient enforce trust_env=False (ignoring HTTP_PROXY) and follow_redirects=False."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")

    redirect_target_hits = {"count": 0}

    class _ProxyAndRedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                raw = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            redirect_target_hits["count"] += 1
            self.send_response(200)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path in ("/diagnose", "/tickets"):
                self.send_response(307)
                self.send_header("Location", "/redirected")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            redirect_target_hits["count"] += 1
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    with _LoopbackHTTPServer(_ProxyAndRedirectHandler) as srv:
        settings = Settings(
            _env_file=None,
            dm_ml_api_url=srv.base_url,
            dm_toir_api_url=srv.base_url,
            dm_http_timeout_seconds=3.0,
            dm_toir_timeout_seconds=3.0,
        )
        with MLClient.from_settings(settings) as ml_client, TOiRClient.from_settings(settings) as toir_client:
            assert ml_client.client._trust_env is False
            assert ml_client.client.follow_redirects is False
            assert toir_client.client._trust_env is False
            assert toir_client.client.follow_redirects is False

            # Requests reach loopback directly despite broken HTTP_PROXY in environment.
            assert ml_client.health_check() is True
            assert toir_client.health_check() is True

            # 307 redirects are refused rather than followed.
            with pytest.raises(MLContractError, match="redirect"):
                ml_client.diagnose("M333YK47", "S-0005")
            with pytest.raises(TOiRRejectedError) as exc_redir:
                toir_client.create_ticket(sample_ticket_draft.to_toir_payload())
            assert exc_redir.value.http_status == 307
            assert redirect_target_hits["count"] == 0


def test_t_int_08_loopback_tcp_drop_and_timeout_strictly_one_request_and_submit_unknown(
    tmp_path: Path,
    sample_ticket_draft: TicketDraft,
) -> None:
    """T-INT-08: Loopback TCP mid-response drop & read timeout send strictly 1 POST (0 retries) -> SUBMIT_UNKNOWN."""
    # ~40-LOC loopback TCP fault-injection proxy that drops connection mid-response.
    def _run_fault_proxy(mode: str) -> tuple[int, dict[str, int], threading.Event, threading.Thread]:
        stats = {"request_count": 0}
        stop_event = threading.Event()
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(5)
        srv_sock.settimeout(0.2)
        port = srv_sock.getsockname()[1]

        def _serve() -> None:
            try:
                while not stop_event.is_set():
                    try:
                        conn, _addr = srv_sock.accept()
                    except TimeoutError:
                        continue
                    with conn:
                        conn.settimeout(2.0)
                        buf = b""
                        while b"\r\n\r\n" not in buf:
                            chunk = conn.recv(4096)
                            if not chunk:
                                break
                            buf += chunk
                        stats["request_count"] += 1
                        if mode == "drop_mid_response":
                            conn.sendall(b"HTTP/1.1 201 Created\r\nContent-Length: 42\r\n\r\n{\"ticket_id\":")
                            conn.close()
                        elif mode == "timeout":
                            stop_event.wait(timeout=1.5)
            finally:
                srv_sock.close()

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()
        return port, stats, stop_event, thread

    db_path = tmp_path / "t_st_int_08.sqlite3"
    store = SQLiteStateStore(db_path)
    try:
        # Scenario A: TCP mid-response drop -> strictly 1 request -> TOiRUnknownOutcomeError -> SUBMIT_UNKNOWN.
        port_drop, stats_drop, stop_drop, thread_drop = _run_fault_proxy("drop_mid_response")
        try:
            chat_id, _tok, _cv, draft = _prepare_draft_ready_chat(
                store, vehicle_id="M333YK47", session_id="S-0005", draft_id="draft-drop"
            )
            sub = store.acquire_submission_lock(chat_id, draft, "idem-tcp-drop", "corr-tcp-drop")
            with TOiRClient(base_url=f"http://127.0.0.1:{port_drop}", timeout_seconds=2.0) as toir_client:
                with pytest.raises(TOiRUnknownOutcomeError):
                    toir_client.create_ticket(draft.to_toir_payload())
            assert stats_drop["request_count"] == 1

            finalized = store.finalize_submission(
                sub.submission_id,
                lease_generation=sub.lease_generation,
                status=SubmissionStatus.SUBMIT_UNKNOWN,
                error_code="TOIR_OUTCOME_UNKNOWN",
            )
            assert finalized.status == SubmissionStatus.SUBMIT_UNKNOWN
            session = store.get_chat_session(chat_id)
            assert session is not None
            assert session.state == SessionState.SUBMIT_UNKNOWN

            # Retry after SUBMIT_UNKNOWN is strictly blocked.
            with pytest.raises(SubmissionConflictError) as exc_retry:
                store.acquire_submission_lock(chat_id, draft, "idem-tcp-drop-retry", "corr-retry")
            assert exc_retry.value.code == "SUBMISSION_OUTCOME_UNKNOWN"
        finally:
            stop_drop.set()
            thread_drop.join(timeout=5.0)

        # Scenario B: Bounded read timeout -> strictly 1 request, fast bounded failure -> SUBMIT_UNKNOWN.
        port_to, stats_to, stop_to, thread_to = _run_fault_proxy("timeout")
        try:
            t0 = time.monotonic()
            with TOiRClient(base_url=f"http://127.0.0.1:{port_to}", timeout_seconds=0.35) as toir_client:
                with pytest.raises(TOiRUnknownOutcomeError):
                    toir_client.create_ticket(sample_ticket_draft.to_toir_payload())
            elapsed = time.monotonic() - t0
            assert stats_to["request_count"] == 1
            assert elapsed < 3.0
        finally:
            stop_to.set()
            thread_to.join(timeout=5.0)
    finally:
        store.close_all()


# ---------------------------------------------------------------------------
# Security Tests (T-SEC-01)
# ---------------------------------------------------------------------------


def test_t_sec_01_constant_time_hmac_token_auth_and_no_plaintext_storage(tmp_path: Path) -> None:
    """T-SEC-01: authenticate_token uses constant-time HMAC-SHA256 and never persists plaintext tokens."""
    db_path = tmp_path / "t_sec_01.sqlite3"
    store = SQLiteStateStore(db_path, token_secret="super-secret-signing-key")
    try:
        chat1, token1 = store.create_chat_session()
        chat2, token2 = store.create_chat_session()

        assert len(token1) >= 32
        assert token1 != token2

        assert store.authenticate_token(token1) == chat1.chat_id
        assert store.authenticate_token(token2) == chat2.chat_id
        assert store.authenticate_token("invalid-token") is None
        assert store.authenticate_token("") is None

        assert store.verify_chat_token(chat1.chat_id, token1) is True
        assert store.verify_chat_token(chat1.chat_id, token2) is False
        assert store.verify_chat_token("chat-missing", token1) is False

        # Wrong HMAC secret cannot authenticate previously stored token hashes.
        wrong_secret_store = SQLiteStateStore(db_path, token_secret="different-signing-key")
        try:
            assert wrong_secret_store.authenticate_token(token1) is None
            assert wrong_secret_store.verify_chat_token(chat1.chat_id, token1) is False
        finally:
            wrong_secret_store.close_all()

        # Verify source uses hmac.compare_digest for constant-time comparison.
        store_source = (REPO_ROOT / "backend" / "state_store.py").read_text(encoding="utf-8")
        assert "hmac.compare_digest" in store_source
    finally:
        store.close_all()

    # Plaintext token bytes must never appear anywhere inside the SQLite file.
    raw_db_bytes = db_path.read_bytes()
    assert token1.encode("utf-8") not in raw_db_bytes
    assert token2.encode("utf-8") not in raw_db_bytes


# ---------------------------------------------------------------------------
# Operational CLI & Layer Isolation Checks
# ---------------------------------------------------------------------------


def test_state_cli_backup_integrity_restore_and_orphan_recovery(tmp_path: Path) -> None:
    """scripts/state.py performs online WAL backup, integrity check, restore verification, and recovery."""
    db_path = tmp_path / "live.sqlite3"
    backup_path = tmp_path / "backups" / "snapshot.sqlite3"
    restored_path = tmp_path / "restored" / "live_restored.sqlite3"

    store = SQLiteStateStore(db_path)
    try:
        chat_id, _tok, _cv, draft = _prepare_draft_ready_chat(store)
        _ = store.acquire_submission_lock(chat_id, draft, "idem-cli-orphan", "corr-cli")

        # Online WAL backup works while live store holds active WAL connections.
        backup_report = state_cli.online_backup(db_path, backup_path, verify=True)
        assert backup_report["ok"] is True
        assert backup_report["integrity"]["ok"] is True
        assert backup_report["integrity"]["row_counts"]["ticket_submissions"] == 1
    finally:
        store.close_all()

    restore_report = state_cli.restore_backup(backup_path, restored_path, force=False)
    assert restore_report["ok"] is True
    assert restore_report["integrity"]["row_counts"]["ticket_submissions"] == 1

    dry_run = state_cli.recover_orphans(restored_path, dry_run=True)
    assert dry_run["ok"] is True
    assert dry_run["orphaned_submissions"] == 1
    assert dry_run["recovered_count"] == 0

    recovered = state_cli.recover_orphans(restored_path, dry_run=False)
    assert recovered["ok"] is True
    assert recovered["recovered_count"] == 1

    # Verify CLI invocation exits cleanly with valid JSON output.
    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-B",
            str(REPO_ROOT / "scripts" / "state.py"),
            "integrity",
            "--db",
            str(restored_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["ok"] is True


def test_backend_layer_isolation_and_ml_service_timeout() -> None:
    """Backend adapter and store modules have zero cross-lane imports and bounded ML timeout handling."""
    forbidden_roots = {"rag", "agent", "economics"}
    forbidden_backend_submodules = {"backend.api", "backend.middleware", "backend.manual_pages"}
    owned_python_files = [
        REPO_ROOT / "backend" / "__init__.py",
        REPO_ROOT / "backend" / "fleet_catalog.py",
        REPO_ROOT / "backend" / "ml_client.py",
        REPO_ROOT / "backend" / "toir_client.py",
        REPO_ROOT / "backend" / "state_store.py",
        REPO_ROOT / "scripts" / "state.py",
    ]
    for py_file in owned_python_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in forbidden_roots, f"{py_file.name} imports {alias.name}"
                    assert alias.name not in forbidden_backend_submodules
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert root not in forbidden_roots, f"{py_file.name} imports {node.module}"
                assert node.module not in forbidden_backend_submodules

    def _timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated ml timeout")

    with MLClient(
        base_url="http://127.0.0.1:8001",
        timeout_seconds=1.0,
        transport=httpx.MockTransport(_timeout_handler),
    ) as ml_client:
        assert ml_client.health_check() is False
        with pytest.raises(MLServiceUnavailableError):
            ml_client.diagnose("M333YK47", "S-0005")


def test_cancellation_state_guards_and_durable_recovery(tmp_path: Path) -> None:
    """Cancelled sessions block stale draft/assistant commits and SUBMITTING forbids cancellation."""
    db_path = tmp_path / "cancel_state.sqlite3"
    store1 = SQLiteStateStore(db_path)
    try:
        chat_id, _tok, cv, draft = _prepare_draft_ready_chat(
            store1, vehicle_id="CAN-01", session_id="S-CAN-01", draft_id="draft-can-1"
        )
        cancelled = store1.transition_state(
            chat_id,
            SessionState.CANCELLED,
            expected_context_version=cv,
        )
        assert cancelled.state == SessionState.CANCELLED

        with pytest.raises(InvalidStateTransitionError):
            store1.save_draft(draft)
        with pytest.raises(InvalidStateTransitionError):
            store1.patch_draft(
                chat_id,
                draft.draft_id,
                expected_version=1,
                expected_version_hash=draft.version_hash,
                patched=draft.model_copy(update={"conclusion": "Правка после отмены."}),
            )
        with pytest.raises(InvalidStateTransitionError):
            store1.append_message(
                chat_id,
                ChatMessage(
                    message_id=0,
                    chat_id=chat_id,
                    context_version=cv,
                    role="assistant",
                    content="Ответ отменённого воркера",
                    correlation_id="corr-can-asst",
                    created_at="2026-11-20T09:10:00Z",
                ),
            )
        with pytest.raises(StaleDraftError):
            store1.verify_draft_for_boundary(chat_id, draft.draft_id)
        with pytest.raises(InvalidStateTransitionError):
            store1.acquire_submission_lock(chat_id, draft, "idem-can-1", "corr-can-sub")

        sys_msg = store1.append_message(
            chat_id,
            ChatMessage(
                message_id=0,
                chat_id=chat_id,
                context_version=cv,
                role="system",
                content="Операция отменена пользователем.",
                correlation_id="corr-can-sys",
                created_at="2026-11-20T09:10:01Z",
            ),
        )
        assert sys_msg.message_id >= 1

        # Second session in SUBMITTING cannot be cancelled or context-switched.
        chat_sub, _tok2, cv2, draft2 = _prepare_draft_ready_chat(
            store1, vehicle_id="CAN-02", session_id="S-CAN-02", draft_id="draft-can-2"
        )
        _ = store1.acquire_submission_lock(chat_sub, draft2, "idem-can-2", "corr-can-2")
        with pytest.raises(InvalidStateTransitionError):
            store1.transition_state(
                chat_sub,
                SessionState.CANCELLED,
                expected_context_version=cv2,
            )
        with pytest.raises(InvalidStateTransitionError):
            store1.transition_state(
                chat_sub,
                SessionState.SELECTED,
                expected_context_version=cv2,
                increment_context=True,
                vehicle_id="OTHER",
                session_id="S-OTHER",
                engine_model="ЯМЗ-536",
            )
    finally:
        store1.close_all()

    # Verify CANCELLED persists across restart and can retry via FETCHING_DIAGNOSIS.
    store2 = SQLiteStateStore(db_path)
    try:
        persisted = store2.get_chat_session(chat_id)
        assert persisted is not None
        assert persisted.state == SessionState.CANCELLED
        retried = store2.transition_state(
            chat_id,
            SessionState.FETCHING_DIAGNOSIS,
            expected_context_version=cv,
        )
        assert retried.state == SessionState.FETCHING_DIAGNOSIS
    finally:
        store2.close_all()
