"""Foundation contract, configuration, 16-state FSM, proof, and hygiene tests."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any, get_type_hints

import pytest
from pydantic import ValidationError

from config.settings import CANONICAL_ENV_VARS, Settings
from contracts import models as contracts_models
from contracts import ports as contracts_ports
from contracts.models import (
    ALLOWED_STATE_TRANSITIONS,
    CANCELLABLE_STATES,
    CONTEXT_SWITCH_FORBIDDEN_STATES,
    OFFICIAL_FAULT_TYPES,
    OFFICIAL_MANUALS,
    TOIR_REFERENCE_WIRE_ALLOWED_KEYS,
    TOIR_WIRE_ALLOWED_KEYS,
    URGENCY_OPERATIONAL_MEANINGS,
    ApiErrorEnvelope,
    AttemptRecord,
    CapabilityStatus,
    ChatMessage,
    ChatSession,
    ConfirmDraftRequest,
    EvidenceChunk,
    FaultType,
    GroundedItem,
    IndexedPage,
    IndexManifest,
    LLMResponse,
    LLMToolCall,
    ManualEvidenceGap,
    ManualRecord,
    MLDiagnosis,
    PriorityRationale,
    RetrievalResult,
    SessionState,
    SessionSummary,
    SourceConflict,
    StructuredDiagnosticSections,
    SubmissionRecord,
    SubmissionStatus,
    TicketDraft,
    TicketReference,
    TOiRTicketResponse,
    VehicleCard,
    VerificationResult,
    compute_draft_version_hash,
    compute_ml_fact_hash,
    is_transition_allowed,
)
from contracts.ports import (
    ALL_PORTS,
    EngineCapabilityPort,
    FleetCatalogPort,
    HistoryReaderPort,
    LLMProviderPort,
    MLClientPort,
    RetrieverPort,
    StateStorePort,
    TOiRClientPort,
    VerifierPort,
)
from scripts import license_gate

REPO_ROOT = Path(__file__).resolve().parent.parent

_INTERNAL_TOP_MODULES: frozenset[str] = frozenset(
    {"config", "contracts", "backend", "rag", "agent", "economics", "scripts", "fixtures", "tests"}
)


def _extract_imported_roots(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


def _bfs_reachable(start: SessionState) -> set[SessionState]:
    visited: set[SessionState] = {start}
    queue: deque[SessionState] = deque([start])
    while queue:
        current = queue.popleft()
        for nxt in ALLOWED_STATE_TRANSITIONS[current]:
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def _parse_env_example(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, _, val = stripped.partition("=")
        values[key.strip()] = val.strip()
    return values


def test_t_ctr_01_layer0_settings_defaults_and_zero_internal_imports(
    clean_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-CTR-01: Layer-0 settings load all 37 defaults, have zero internal imports, and skip disk checks."""
    settings_imports = _extract_imported_roots(REPO_ROOT / "config" / "settings.py")
    assert settings_imports.isdisjoint(_INTERNAL_TOP_MODULES)

    assert len(CANONICAL_ENV_VARS) == 37
    assert len(set(CANONICAL_ENV_VARS)) == 37

    # Instantiate from an empty working directory with no fixtures or state files present.
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None)

    assert settings.dm_host == "0.0.0.0"
    assert settings.dm_port == 8000
    assert settings.dm_log_level == "INFO"
    assert settings.dm_ml_api_url == "http://127.0.0.1:8001"
    assert settings.dm_toir_api_url == "http://127.0.0.1:8002"
    assert settings.dm_http_timeout_seconds == 15.0
    assert settings.dm_toir_timeout_seconds == 10.0
    assert settings.dm_llm_timeout_seconds == 60.0
    assert settings.dm_llm_context_window == 8192
    assert settings.dm_turn_timeout_seconds == 120.0
    assert settings.dm_tool_timeout_seconds == 15.0
    assert settings.dm_draft_tool_timeout_seconds == 60.0
    assert settings.dm_llm_max_tokens == 1024
    assert settings.dm_max_llm_calls_per_turn == 8
    assert settings.dm_max_tokens_per_turn == 40000
    assert settings.dm_vehicles_path == "fixtures/vehicles_fixture.json"
    assert settings.dm_fault_types_path == "fixtures/fault_types.json"
    assert settings.dm_index_dir == "fixtures/index"
    assert settings.dm_manuals_dir == ""
    assert settings.dm_sqlite_path == "data/state/digital_mechanic.sqlite3"
    assert settings.dm_token_secret == "dev-only-change-me"
    assert settings.dm_llm_provider == "openai_compat"
    assert settings.dm_llm_base_url == "http://127.0.0.1:11434/v1"
    assert settings.dm_llm_api_key == ""
    assert settings.dm_llm_model == "qwen2.5:14b"
    assert settings.dm_llm_cloud_base_url == ""
    assert settings.dm_llm_cloud_model == ""
    assert settings.dm_llm_cloud_api_key == ""
    assert settings.dm_llm_cloud_timeout_seconds == 20.0
    assert settings.dm_allow_external_manual_egress is False
    assert (
        settings.dm_llm_trusted_local_hosts
        == "localhost,127.0.0.1,::1,host.docker.internal,ollama,vllm,llm,llama-server"
    )
    assert "llama-server" in settings.trusted_local_hosts()
    assert settings.dm_llm_daily_budget_usd == 10.0
    assert settings.dm_warning_confidence_threshold == 0.65
    assert settings.dm_min_ticket_confidence == 0.0
    assert settings.dm_enable_voice_input is True
    assert settings.dm_rate_limit_per_min == 60
    assert settings.dm_domain == "localhost"

    # Verify Settings fields and root .env.example cover the exact same 33 canonical variables.
    assert {name.upper() for name in Settings.model_fields} == set(CANONICAL_ENV_VARS)
    env_example_map = _parse_env_example(REPO_ROOT / ".env.example")
    assert set(env_example_map.keys()) == set(CANONICAL_ENV_VARS)
    assert env_example_map["DM_ALLOW_EXTERNAL_MANUAL_EGRESS"] == "0"
    assert env_example_map["DM_ENABLE_VOICE_INPUT"] == "1"
    assert env_example_map["DM_LLM_CONTEXT_WINDOW"] == "8192"


def test_t_ctr_02_settings_compatibility_aliases(
    clean_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-CTR-02: Compatibility aliases bind cleanly and canonical variables take precedence."""
    monkeypatch.setenv("MOCK_ML_URL", "http://mock-ml:9001")
    monkeypatch.setenv("MOCK_TOIR_URL", "http://mock-toir:9002")
    monkeypatch.setenv("DM_CONFIDENCE_WARNING_MIN", "0.72")

    aliased = Settings(_env_file=None)
    assert aliased.dm_ml_api_url == "http://mock-ml:9001"
    assert aliased.dm_toir_api_url == "http://mock-toir:9002"
    assert aliased.dm_warning_confidence_threshold == pytest.approx(0.72)

    monkeypatch.setenv("DM_ML_API_URL", "http://canonical-ml:8001")
    monkeypatch.setenv("DM_TOIR_API_URL", "http://canonical-toir:8002")
    monkeypatch.setenv("DM_WARNING_CONFIDENCE_THRESHOLD", "0.60")

    canonical = Settings(_env_file=None)
    assert canonical.dm_ml_api_url == "http://canonical-ml:8001"
    assert canonical.dm_toir_api_url == "http://canonical-toir:8002"
    assert canonical.dm_warning_confidence_threshold == pytest.approx(0.60)


def test_t_ctr_03_nine_sync_ports_and_29_dtos(
    sample_ml_diagnosis: MLDiagnosis,
    sample_evidence_chunk: EvidenceChunk,
    sample_ticket_reference: TicketReference,
    sample_ticket_draft: TicketDraft,
) -> None:
    """T-CTR-03: All 9 ports are synchronous Protocols and all 29 DTOs/enums validate cleanly."""
    assert _extract_imported_roots(REPO_ROOT / "contracts" / "models.py").isdisjoint(
        _INTERNAL_TOP_MODULES
    )
    ports_imports = _extract_imported_roots(REPO_ROOT / "contracts" / "ports.py")
    assert ports_imports & _INTERNAL_TOP_MODULES == {"contracts"}

    expected_ports: dict[type[Any], set[str]] = {
        FleetCatalogPort: {
            "list_vehicles",
            "get_vehicle",
            "list_sessions",
            "get_fault_type",
            "list_fault_types",
        },
        MLClientPort: {"diagnose", "health_check"},
        TOiRClientPort: {"create_ticket", "health_check"},
        StateStorePort: {
            "create_chat_session",
            "authenticate_token",
            "verify_chat_token",
            "get_chat_session",
            "transition_state",
            "append_message",
            "list_messages",
            "is_page_cited_in_chat",
            "save_draft",
            "load_draft",
            "patch_draft",
            "acquire_submission_lock",
            "finalize_submission",
            "recover_orphaned_submissions",
            "list_submitted_tickets_for_vehicle",
            "record_attempt",
            "list_attempts",
            "close_all",
        },
        EngineCapabilityPort: {
            "get_engine_group",
            "get_documents_for_engine",
            "get_capability_status",
            "get_manual_record",
        },
        RetrieverPort: {"search", "get_page_text", "get_index_manifest"},
        VerifierPort: {
            "verify_answer",
            "verify_ticket_draft",
            "verify_patched_draft",
            "extract_verified_checks",
            "detect_source_conflicts",
        },
        LLMProviderPort: {"complete_with_tools", "provider_metadata"},
        HistoryReaderPort: {"get_vehicle_history", "get_fleet_summary"},
    }

    assert len(ALL_PORTS) == 9
    assert set(ALL_PORTS) == set(expected_ports.keys())
    for port_cls, expected_methods in expected_ports.items():
        assert getattr(port_cls, "_is_protocol", False) is True
        actual_methods = {
            name
            for name, member in port_cls.__dict__.items()
            if callable(member) and not name.startswith("_")
        }
        assert actual_methods == expected_methods
        for method_name in expected_methods:
            fn = getattr(port_cls, method_name)
            assert not inspect.iscoroutinefunction(fn), f"{port_cls.__name__}.{method_name} must be sync"

    # Verify all 29 canonical DTOs/enums exist and validate cleanly.
    all_29_types = (
        SessionState,
        SubmissionStatus,
        CapabilityStatus,
        ManualRecord,
        FaultType,
        VehicleCard,
        SessionSummary,
        ChatSession,
        ChatMessage,
        MLDiagnosis,
        TOiRTicketResponse,
        TicketReference,
        GroundedItem,
        PriorityRationale,
        ManualEvidenceGap,
        SourceConflict,
        StructuredDiagnosticSections,
        TicketDraft,
        IndexedPage,
        EvidenceChunk,
        IndexManifest,
        RetrievalResult,
        VerificationResult,
        LLMToolCall,
        LLMResponse,
        AttemptRecord,
        SubmissionRecord,
        ConfirmDraftRequest,
        ApiErrorEnvelope,
    )
    assert len(all_29_types) == 29
    for dto_cls in all_29_types:
        assert hasattr(contracts_models, dto_cls.__name__)

    assert {s.value for s in SubmissionStatus} == {
        "SUBMITTING",
        "SUBMITTED",
        "SUBMIT_FAILED",
        "SUBMIT_UNKNOWN",
    }
    assert "UNKNOWN" not in {s.value for s in SubmissionStatus}
    assert {c.value for c in CapabilityStatus} == {
        "SUPPORTED_IN_MANUAL",
        "PHYSICALLY_IMPOSSIBLE",
        "NOT_COVERED_IN_ENGINE_MANUAL",
    }

    vehicle = VehicleCard(
        vehicle_id="M333YK47",
        plate="M333YK47",
        model=None,
        engine_model="ЯМЗ-236М2",
        engine_group="G1",
        session_count=4,
    )
    assert vehicle.model is None

    summary = SessionSummary(
        session_id="S-0005",
        vehicle_id="M333YK47",
        recorded_at="2026-11-20T08:00:00Z",
        status="anomaly",
        signal_quality="good",
        anomaly_score=0.76,
        confidence=0.73,
        anomaly_type="F08",
    )
    assert summary.anomaly_type == "F08"

    chat_session = ChatSession(
        chat_id="chat-0001",
        state=SessionState.DRAFT_READY,
        context_version=2,
        vehicle_id="M333YK47",
        session_id="S-0005",
        engine_model="ЯМЗ-236М2",
        active_draft_id=sample_ticket_draft.draft_id,
        created_at="2026-11-20T08:00:00Z",
        updated_at="2026-11-20T08:05:00Z",
    )
    assert chat_session.context_version == 2

    conflict_ref_b = TicketReference(
        document_id=OFFICIAL_MANUALS[1].document_id,
        manual=OFFICIAL_MANUALS[1].manual_citation,
        pdf_page=269,
        verbatim_quote="Проверку выполнять не ранее чем через 15 мин после остановки двигателя.",
        chunk_id="chunk-g1-rep-p269-01",
        document_sha256=OFFICIAL_MANUALS[1].sha256,
        document_version="1.0.0",
        index_version="idx-2026.11-test",
    )
    conflict = SourceConflict(
        conflict_kind="condition_polarity",
        topic="Интервал ожидания после остановки двигателя перед регулировкой клапанов",
        source_a=sample_ticket_reference,
        claim_a="менее чем через 15 минут после остановки",
        source_b=conflict_ref_b,
        claim_b="не ранее чем через 15 мин после остановки",
        conservative_guidance="Проводить проверку на холодном двигателе и уточнить у специалиста.",
    )
    sections = StructuredDiagnosticSections(
        observations=["Зафиксировано отклонение F08 по результатам акустической диагностики."],
        engineering_hypotheses=["Вероятен износ распылителей форсунок или сбой регулировки ТНВД."],
        manual_checks=sample_ticket_draft.operation_evidence,
        manual_repair_actions=[],
        citations=[sample_ticket_reference],
        limitations=["Требуется инструментальная проверка на стенде."],
        source_conflicts=[conflict],
        evidence_gap=None,
    )
    message = ChatMessage(
        message_id=1,
        chat_id="chat-0001",
        context_version=2,
        role="assistant",
        content="Подготовлена диагностическая сводка и черновик заявки.",
        sections=sections,
        cited_pages=[(sample_ticket_reference.document_id, sample_ticket_reference.pdf_page)],
        correlation_id="corr-0001",
        created_at="2026-11-20T08:05:00Z",
    )
    assert message.sections is not None

    page = IndexedPage(
        document_id=OFFICIAL_MANUALS[0].document_id,
        manual_citation=OFFICIAL_MANUALS[0].manual_citation,
        engine_group="G1",
        pdf_page=37,
        text="Проверка форсунок на стенде.",
        tables=[],
        extraction_mode="native",
        rotation_deg=90,
        ocr_confidence=None,
        ocr_min_numeric_confidence=None,
        numeric_norms_eligible=True,
        has_visual_diagram=True,
        diagram_labels=("Рис. 14",),
    )
    assert page.has_visual_diagram is True
    assert page.diagram_labels == ("Рис. 14",)

    manifest = IndexManifest(
        index_version="idx-2026.11-test",
        snapshot_id="snap-0001",
        extractor_version="1.0.0",
        ocr_backend="none",
        created_at="2026-11-20T08:00:00Z",
        documents=list(OFFICIAL_MANUALS),
        total_pages=1743,
        total_chunks=10,
        citable_chunks=10,
        chunks_content_sha256="b" * 64,
    )
    assert manifest.total_pages == 1743

    retrieval = RetrievalResult(
        engine_model="ЯМЗ-236М2",
        engine_group="G1",
        query="проверка форсунок",
        index_version=manifest.index_version,
        chunks=[sample_evidence_chunk],
        conflicts=[conflict],
        sibling_diversity_applied=True,
    )
    assert retrieval.sibling_diversity_applied is True

    verification = VerificationResult(
        passed=True,
        error_codes=[],
        warnings=[],
        conflicts=[conflict],
        ungrounded_entities=[],
    )
    assert verification.passed is True

    tool_call = LLMToolCall(call_id="tc-1", name="get_ml_diagnosis", arguments={"session_id": "S-0005"})
    llm_resp = LLMResponse(
        content="",
        tool_calls=[tool_call],
        provider="openai_compat",
        model="qwen2.5:14b",
        prompt_tokens=None,
        completion_tokens=None,
        usage_source="unknown_missing",
        latency_ms=420,
        finish_reason="tool_calls",
        correlation_id="corr-0001",
    )
    assert llm_resp.prompt_tokens is None

    submission = SubmissionRecord(
        submission_id="sub-0001",
        chat_id="chat-0001",
        draft_id=sample_ticket_draft.draft_id,
        draft_version=sample_ticket_draft.draft_version,
        version_hash=sample_ticket_draft.version_hash,
        vehicle_id=sample_ml_diagnosis.vehicle_id,
        session_id=sample_ml_diagnosis.session_id,
        idempotency_key="idem-0001",
        lease_generation=1,
        status=SubmissionStatus.SUBMITTED,
        external_ticket_id="TKT-0001",
        http_status=201,
        error_code=None,
        correlation_id="corr-0001",
        created_at="2026-11-20T08:06:00Z",
        updated_at="2026-11-20T08:06:01Z",
    )
    assert submission.lease_generation == 1

    toir_resp = TOiRTicketResponse(ticket_id="TKT-0001", status="created")
    assert toir_resp.status == "created"

    confirm_via_canonical = ConfirmDraftRequest(
        draft_version=1,
        version_hash=sample_ticket_draft.version_hash,
        inspection_acknowledged=True,
        mechanic_name="Иванов И.И.",
    )
    confirm_via_alias = ConfirmDraftRequest.model_validate(
        {
            "draft_version": 1,
            "version_hash": sample_ticket_draft.version_hash,
            "warning_acknowledged": True,
        }
    )
    assert confirm_via_canonical.inspection_acknowledged is True
    assert confirm_via_alias.inspection_acknowledged is True

    error_env = ApiErrorEnvelope(
        code="WARNING_ACK_REQUIRED",
        message_ru="Требуется подтверждение осмотра механиком.",
        retryable=False,
        details={"requires_ack": True},
        correlation_id="corr-0001",
    )
    assert error_env.code == "WARNING_ACK_REQUIRED"
    assert hasattr(contracts_ports, "EngineCapabilityPort")


def test_t_ctr_04_ticket_draft_to_toir_payload_exact_eight_fields(
    sample_ticket_draft: TicketDraft,
) -> None:
    """T-CTR-04: TicketDraft.to_toir_payload() emits exact 8 external wire fields and strips internals."""
    payload = sample_ticket_draft.to_toir_payload()
    assert set(payload.keys()) == TOIR_WIRE_ALLOWED_KEYS
    assert len(payload) == 8

    for forbidden_internal_key in (
        "draft_id",
        "draft_version",
        "version_hash",
        "context_version",
        "chat_id",
        "urgency_rationale",
        "operation_evidence",
        "ml_fact_hash",
        "can_submit",
        "requires_ack",
        "inspection_acknowledged",
        "human_edited",
        "evidence_gap",
    ):
        assert forbidden_internal_key not in payload

    assert payload["vehicle_id"] == "M333YK47"
    assert payload["session_id"] == "S-0005"
    assert payload["anomaly_type"] == "F08"
    assert payload["urgency"] == "medium"
    assert payload["operations"] == sample_ticket_draft.operations
    assert payload["spare_parts"] == sample_ticket_draft.spare_parts
    assert len(payload["references"]) == 1
    assert set(payload["references"][0].keys()) == TOIR_REFERENCE_WIRE_ALLOWED_KEYS
    assert payload["references"][0] == {"manual": "236-3902150-Б РЭ", "pdf_page": 37}


def test_t_ctr_05_draft_gap_priority_rationale_and_nullable_attempt_record(
    sample_ml_diagnosis: MLDiagnosis,
    sample_ticket_reference: TicketReference,
    sample_ticket_draft: TicketDraft,
) -> None:
    """T-CTR-05: Reject removed fallback field, accept ManualEvidenceGap, enforce operational_meaning & None!=0."""
    raw = sample_ticket_draft.model_dump()
    raw["is_general_inspection_fallback"] = True
    with pytest.raises(ValidationError):
        TicketDraft.model_validate(raw)

    gap = ManualEvidenceGap(
        reason_code="NOT_COVERED_IN_ENGINE_MANUAL",
        engine_model="ЗМЗ-5234.10",
        fault_code="F10",
        checked_documents=["G3-ZMZ5234-REP"],
        recommendation_text="Направить узел на внепродуктовую дефектовку: в руководстве по двигателю нет процедуры.",
    )
    non_submittable = TicketDraft(
        draft_id="draft-gap-1",
        draft_version=1,
        version_hash="0" * 64,
        context_version=1,
        chat_id="chat-gap",
        vehicle_id="V-001",
        session_id="S-001",
        anomaly_type="F10",
        conclusion="Недостаточно подтверждённых процедур в руководстве по данному двигателю.",
        urgency="low",
        urgency_rationale=PriorityRationale(
            urgency="low",
            operational_meaning=URGENCY_OPERATIONAL_MEANINGS["low"],
            base_fault_urgency="low",
            score_adjustment_note="Критичность по коду F10.",
        ),
        operations=[],
        operation_evidence=[],
        ml_fact_hash=compute_ml_fact_hash(sample_ml_diagnosis),
        spare_parts=[],
        references=[],
        can_submit=False,
        requires_ack=False,
        inspection_acknowledged=False,
        evidence_gap=gap,
    ).with_computed_version_hash()
    assert non_submittable.evidence_gap == gap
    with pytest.raises(ValueError, match="non-submittable"):
        non_submittable.to_toir_payload()

    # Empty operation_evidence must still reject unattested references.
    with pytest.raises(ValidationError, match="exact union"):
        TicketDraft.model_validate(
            {
                **non_submittable.model_dump(),
                "references": [sample_ticket_reference.model_dump()],
            }
        )

    # PriorityRationale uses canonical operational_meaning and keeps prohibition_reference coupled to the flag.
    with pytest.raises(ValidationError):
        PriorityRationale.model_validate(
            {
                "urgency": "high",
                "operational_meaning_ru": URGENCY_OPERATIONAL_MEANINGS["high"],
                "base_fault_urgency": "high",
                "score_adjustment_note": "note",
            }
        )
    with pytest.raises(ValidationError):
        PriorityRationale(
            urgency="high",
            operational_meaning=URGENCY_OPERATIONAL_MEANINGS["high"],
            base_fault_urgency="high",
            score_adjustment_note="note",
            explicit_dispatch_prohibition=True,
            prohibition_reference=None,
        )
    with pytest.raises(ValidationError, match="prohibition_reference must be None"):
        PriorityRationale(
            urgency="medium",
            operational_meaning=URGENCY_OPERATIONAL_MEANINGS["medium"],
            base_fault_urgency="medium",
            score_adjustment_note="note",
            explicit_dispatch_prohibition=False,
            prohibition_reference=sample_ticket_reference,
        )

    # VerificationResult enforces the same two-way prohibition_reference invariant.
    with pytest.raises(ValidationError):
        VerificationResult(
            passed=True,
            error_codes=[],
            warnings=[],
            conflicts=[],
            explicit_dispatch_prohibition=True,
            prohibition_reference=None,
        )
    with pytest.raises(ValidationError, match="prohibition_reference must be None"):
        VerificationResult(
            passed=True,
            error_codes=[],
            warnings=[],
            conflicts=[],
            explicit_dispatch_prohibition=False,
            prohibition_reference=sample_ticket_reference,
        )

    # AttemptRecord preserves None for unknown usage and rejects silent coercion to 0.
    unknown_attempt = AttemptRecord(
        attempt_id="att-1",
        chat_id="chat-1",
        scenario_id="C1",
        correlation_id="corr-1",
        step_kind="answer_generation",
        provider="openai_compat",
        model="qwen2.5:14b",
        prompt_tokens=None,
        completion_tokens=None,
        embedding_tokens=None,
        llm_cost_usd=None,
        embedding_cost_usd=None,
        usage_source="unknown_missing",
        accounting_complete=False,
        latency_ms=800,
        succeeded=True,
        created_at="2026-11-20T08:00:00Z",
    )
    assert unknown_attempt.prompt_tokens is None
    assert unknown_attempt.completion_tokens is None
    assert unknown_attempt.embedding_tokens is None
    assert unknown_attempt.llm_cost_usd is None
    assert unknown_attempt.embedding_cost_usd is None

    with pytest.raises(ValidationError):
        AttemptRecord(
            attempt_id="att-bad-0",
            chat_id="chat-1",
            scenario_id="C1",
            correlation_id="corr-1",
            step_kind="answer_generation",
            provider="openai_compat",
            model="qwen2.5:14b",
            prompt_tokens=0,
            completion_tokens=0,
            llm_cost_usd=0.0,
            usage_source="unknown_missing",
            accounting_complete=False,
            latency_ms=100,
            succeeded=True,
            created_at="2026-11-20T08:00:00Z",
        )

    for bad_source, bad_fields in (
        ("unknown_missing", {"embedding_tokens": 0, "embedding_cost_usd": None}),
        ("unknown_missing", {"embedding_tokens": None, "embedding_cost_usd": 0.0}),
        ("unknown_invalid", {"embedding_tokens": 0, "embedding_cost_usd": 0.0}),
    ):
        with pytest.raises(ValidationError):
            AttemptRecord(
                attempt_id="att-bad-embed",
                chat_id="chat-1",
                scenario_id="C1",
                correlation_id="corr-1",
                step_kind="query_embedding",
                provider="embedding_api",
                model="bge-m3",
                prompt_tokens=None,
                completion_tokens=None,
                llm_cost_usd=None,
                usage_source=bad_source,
                accounting_complete=False,
                latency_ms=45,
                succeeded=True,
                created_at="2026-11-20T08:00:00Z",
                **bad_fields,
            )

    with pytest.raises(ValidationError):
        AttemptRecord(
            attempt_id="att-bad-complete",
            chat_id="chat-1",
            scenario_id="C1",
            correlation_id="corr-1",
            step_kind="query_embedding",
            provider="embedding_api",
            model="bge-m3",
            usage_source="unknown_missing",
            accounting_complete=True,
            latency_ms=45,
            succeeded=True,
            created_at="2026-11-20T08:00:00Z",
        )

    lexical_attempt = AttemptRecord(
        attempt_id="att-bm25",
        chat_id="chat-1",
        scenario_id="C1",
        correlation_id="corr-1",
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
        latency_ms=12,
        succeeded=True,
        created_at="2026-11-20T08:00:00Z",
    )
    assert lexical_attempt.embedding_tokens == 0
    assert lexical_attempt.embedding_cost_usd == 0.0


def test_t_ctr_06_official_manuals_and_fault_types_without_rag_import() -> None:
    """T-CTR-06: Immutable OFFICIAL_MANUALS (6 records, 1743 pages) & F01..F14 work without rag/."""
    # Check imports in a fresh interpreter, independent of other collected test modules.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from contracts.models import OFFICIAL_MANUALS, OFFICIAL_FAULT_TYPES; "
            "assert not any(n == 'rag' or n.startswith('rag.') for n in sys.modules)",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert len(OFFICIAL_MANUALS) == 6
    assert sum(m.pages for m in OFFICIAL_MANUALS) == 1743

    expected_by_id = {
        "G1-YAMZ236M2-OP": (
            "236-3902150-Б РЭ",
            172,
            "4268a9519e02a668a826fe6d154de0360f6767015868ca2de7410ba570d73dd1",
        ),
        "G1-YAMZ236M2-REP": (
            "236.01.01 РК",
            287,
            "231e067ea9d220dec0ab7629bf19fbbf59d29e01d81e9f3bf5b0b1dee76a141b",
        ),
        "G2-YAMZ536-OP": (
            "536.3902150 РЭ",
            285,
            "402bc070b9f63d9aab3058e44e8418fcfaf5b9198f7a22a4cc93d9bbef94a7c3",
        ),
        "G2-YAMZ536-REP": (
            "536.01.02 РК",
            603,
            "9b8b920c6757ee2492d97d0d29159507219997ba05678d835d778ba25e402828",
        ),
        "G3-ZMZ5234-REP": (
            "Двигатели ЗМЗ-5234.10 со сцеплением. Руководство по ремонту",
            158,
            "1abd24d9c7f81167a895bec4372bc439e85995aa6207349d8b6e8edb4eac9c09",
        ),
        "G4-ZMZ409-COMB": (
            "ЗМЗ-40904.10 и ЗМЗ-40905.10: Руководство по эксплуатации, "
            "техническому обслуживанию и ремонту",
            238,
            "99cf64334c578d668ce67bc4c9a1d7b0bb1e9c59ddac982b6061ea18533a7147",
        ),
    }

    actual_by_id = {m.document_id: (m.manual_citation, m.pages, m.sha256) for m in OFFICIAL_MANUALS}
    assert actual_by_id == expected_by_id

    with pytest.raises(ValidationError):
        OFFICIAL_MANUALS[0].pages = 999  # type: ignore[misc]

    assert len(OFFICIAL_FAULT_TYPES) == 14
    assert [ft.code for ft in OFFICIAL_FAULT_TYPES] == [f"F{i:02d}" for i in range(1, 15)]
    expected_fault_urgencies = {
        "F01": "medium",
        "F02": "high",
        "F03": "high",
        "F04": "low",
        "F05": "low",
        "F06": "low",
        "F07": "low",
        "F08": "medium",
        "F09": "medium",
        "F10": "low",
        "F11": "low",
        "F12": "medium",
        "F13": "medium",
        "F14": "high",
    }
    assert {ft.code: ft.base_urgency for ft in OFFICIAL_FAULT_TYPES} == expected_fault_urgencies
    with pytest.raises(ValidationError):
        OFFICIAL_FAULT_TYPES[0].title = "Изменено"  # type: ignore[misc]


def test_t_ctr_07_proof_contract_ml_hash_and_wire_allowlist(
    sample_ml_diagnosis: MLDiagnosis,
    sample_ticket_reference: TicketReference,
    sample_ticket_draft: TicketDraft,
) -> None:
    """T-CTR-07: Proof fields, ordered operation mapping, ML hash, VerifierPort, and 8-field wire allowlist."""
    # 1. Required proof fields on TicketReference and malformed/empty proof rejection.
    required_ref_fields = (
        "document_id",
        "manual",
        "pdf_page",
        "verbatim_quote",
        "chunk_id",
        "document_sha256",
        "document_version",
        "index_version",
    )
    assert tuple(TicketReference.model_fields.keys()) == required_ref_fields
    base_ref_dict = sample_ticket_reference.model_dump()

    for field_name in required_ref_fields:
        missing = {k: v for k, v in base_ref_dict.items() if k != field_name}
        with pytest.raises(ValidationError):
            TicketReference.model_validate(missing)

    for str_field in ("document_id", "manual", "verbatim_quote", "chunk_id", "document_version", "index_version"):
        blank = {**base_ref_dict, str_field: "   "}
        with pytest.raises(ValidationError):
            TicketReference.model_validate(blank)

    with pytest.raises(ValidationError):
        TicketReference.model_validate({**base_ref_dict, "pdf_page": 0})
    with pytest.raises(ValidationError):
        TicketReference.model_validate({**base_ref_dict, "document_sha256": "not-a-sha256"})

    # 2. GroundedItem requires explicit required_conditions and non-empty references.
    with pytest.raises(ValidationError):
        GroundedItem.model_validate(
            {
                "text": "Проверить зазор клапанов.",
                "references": [base_ref_dict],
                "item_kind": "check",
            }
        )
    with pytest.raises(ValidationError):
        GroundedItem(
            text="Проверить зазор клапанов.",
            references=[],
            item_kind="check",
            required_conditions=[],
        )
    with pytest.raises(ValidationError):
        GroundedItem(
            text="Проверить зазор клапанов.",
            references=[sample_ticket_reference],
            item_kind="check",
            required_conditions=["   "],
        )

    # 3. Ordered 1:1 operation_evidence mapping, actionable item_kind, and exact reference union.
    ref_b = TicketReference(
        document_id=OFFICIAL_MANUALS[1].document_id,
        manual=OFFICIAL_MANUALS[1].manual_citation,
        pdf_page=104,
        verbatim_quote="Проверить герметичность топливопроводов высокого давления.",
        chunk_id="chunk-g1-rep-p104-02",
        document_sha256=OFFICIAL_MANUALS[1].sha256,
        document_version="1.0.0",
        index_version="idx-2026.11-test",
    )
    op_a = sample_ticket_draft.operations[0]
    op_b = "Проверить герметичность топливопроводов высокого давления."
    item_a = sample_ticket_draft.operation_evidence[0]
    item_b = GroundedItem(
        text=op_b,
        references=[ref_b],
        item_kind="check",
        required_conditions=[],
    )

    # Swapped order must fail validation.
    with pytest.raises(ValidationError, match="exact order"):
        TicketDraft.model_validate(
            {
                **sample_ticket_draft.model_dump(),
                "operations": [op_a, op_b],
                "operation_evidence": [item_b.model_dump(), item_a.model_dump()],
                "references": [sample_ticket_reference.model_dump(), ref_b.model_dump()],
            }
        )

    # Non-actionable item_kind='norm' in operation_evidence must fail validation.
    norm_item = GroundedItem(
        text=op_a,
        references=[sample_ticket_reference],
        item_kind="norm",
        required_conditions=[],
    )
    with pytest.raises(ValidationError, match="actionable"):
        TicketDraft.model_validate(
            {
                **sample_ticket_draft.model_dump(),
                "operation_evidence": [norm_item.model_dump()],
            }
        )

    # Unattested extra reference outside operation_evidence must fail validation.
    with pytest.raises(ValidationError, match="exact union"):
        TicketDraft.model_validate(
            {
                **sample_ticket_draft.model_dump(),
                "references": [sample_ticket_reference.model_dump(), ref_b.model_dump()],
            }
        )

    # Unattested reference attached via prohibition_reference with explicit_dispatch_prohibition=False must fail.
    with pytest.raises(ValidationError, match="prohibition_reference must be None"):
        TicketDraft.model_validate(
            {
                **sample_ticket_draft.model_dump(),
                "urgency_rationale": {
                    **sample_ticket_draft.urgency_rationale.model_dump(),
                    "explicit_dispatch_prohibition": False,
                    "prohibition_reference": ref_b.model_dump(),
                },
                "references": [sample_ticket_reference.model_dump(), ref_b.model_dump()],
            }
        )

    # Empty operation_evidence cannot carry unattested references even when can_submit=False.
    with pytest.raises(ValidationError, match="exact union"):
        TicketDraft.model_validate(
            {
                **sample_ticket_draft.model_dump(),
                "operations": [],
                "operation_evidence": [],
                "references": [ref_b.model_dump()],
                "can_submit": False,
            }
        )

    # Verified explicit dispatch prohibition allows its attested prohibition_reference in draft references.
    prohibited_draft = TicketDraft.model_validate(
        {
            **sample_ticket_draft.model_dump(),
            "urgency": "high",
            "urgency_rationale": {
                "urgency": "high",
                "operational_meaning": URGENCY_OPERATIONAL_MEANINGS["high"],
                "base_fault_urgency": "medium",
                "score_adjustment_note": "Подтверждён запрет эксплуатации в руководстве.",
                "explicit_dispatch_prohibition": True,
                "prohibition_reference": ref_b.model_dump(),
            },
            "references": [sample_ticket_reference.model_dump(), ref_b.model_dump()],
        }
    ).with_computed_version_hash()
    prohibited_wire = prohibited_draft.to_toir_payload()
    assert len(prohibited_wire["references"]) == 2
    assert all(set(r.keys()) == TOIR_REFERENCE_WIRE_ALLOWED_KEYS for r in prohibited_wire["references"])

    # In-place mutation smuggling an unattested reference before serialization is rejected.
    mutated_draft = sample_ticket_draft.model_copy(deep=True)
    mutated_draft.references.append(ref_b)
    with pytest.raises(ValueError, match="exact union"):
        mutated_draft.to_toir_payload()

    # Malformed ml_fact_hash must fail validation.
    with pytest.raises(ValidationError):
        TicketDraft.model_validate({**sample_ticket_draft.model_dump(), "ml_fact_hash": "short"})

    # 4. Canonical ML hash (UTF-8 sorted compact JSON, allow_nan=False, nulls preserved).
    expected_ml_json = json.dumps(
        sample_ml_diagnosis.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    expected_ml_hash = hashlib.sha256(expected_ml_json).hexdigest()
    assert compute_ml_fact_hash(sample_ml_diagnosis) == expected_ml_hash
    assert sample_ml_diagnosis.canonical_fact_hash() == expected_ml_hash

    check_failed_ml = MLDiagnosis(
        vehicle_id="P456AT178",
        session_id="S-0003",
        status="check_failed",
        anomaly_type=None,
        anomaly_title=None,
        anomaly_score=None,
        confidence=None,
        signal_quality="bad",
        description="Запись отбракована: перегрузка микрофона",
        model_version="mock-v1",
    )
    assert len(compute_ml_fact_hash(check_failed_ml)) == 64
    assert compute_ml_fact_hash(check_failed_ml) != expected_ml_hash

    with pytest.raises(ValidationError):
        MLDiagnosis(
            vehicle_id="M333YK47",
            session_id="S-0005",
            status="anomaly",
            anomaly_score=float("nan"),
            signal_quality="good",
            description="invalid",
            model_version="mock-v1",
        )

    # 5. Draft version_hash binds operation_evidence, ml_fact_hash, context_version, draft_version, and ack state.
    assert sample_ticket_draft.verify_version_hash() is True
    assert sample_ticket_draft.version_hash == compute_draft_version_hash(sample_ticket_draft.model_dump(mode="json"))

    ack_toggled = sample_ticket_draft.model_copy(update={"inspection_acknowledged": True})
    assert ack_toggled.compute_version_hash() != sample_ticket_draft.version_hash

    ctx_bumped = sample_ticket_draft.model_copy(update={"context_version": 3})
    assert ctx_bumped.compute_version_hash() != sample_ticket_draft.version_hash

    ml_changed = sample_ticket_draft.model_copy(update={"ml_fact_hash": "f" * 64})
    assert ml_changed.compute_version_hash() != sample_ticket_draft.version_hash

    # 6. Exact VerifierPort signatures (including keyword-only pinned ml).
    sig_answer = inspect.signature(VerifierPort.verify_answer)
    assert list(sig_answer.parameters.keys()) == [
        "self",
        "engine_model",
        "sections",
        "retrieved_chunks",
        "conflicts",
        "ml",
    ]
    assert sig_answer.parameters["ml"].kind == inspect.Parameter.KEYWORD_ONLY
    hints_answer = get_type_hints(VerifierPort.verify_answer)
    assert hints_answer["ml"] == (MLDiagnosis | None)

    sig_draft = inspect.signature(VerifierPort.verify_ticket_draft)
    assert list(sig_draft.parameters.keys()) == ["self", "engine_model", "draft", "retrieved_chunks", "ml"]
    assert sig_draft.parameters["ml"].kind == inspect.Parameter.KEYWORD_ONLY
    assert get_type_hints(VerifierPort.verify_ticket_draft)["ml"] is MLDiagnosis

    sig_patch = inspect.signature(VerifierPort.verify_patched_draft)
    assert list(sig_patch.parameters.keys()) == [
        "self",
        "engine_model",
        "original_draft",
        "patched_draft",
        "retrieved_chunks",
        "ml",
    ]
    assert sig_patch.parameters["ml"].kind == inspect.Parameter.KEYWORD_ONLY
    assert get_type_hints(VerifierPort.verify_patched_draft)["ml"] is MLDiagnosis

    sig_extract = inspect.signature(VerifierPort.extract_verified_checks)
    assert list(sig_extract.parameters.keys()) == [
        "self",
        "engine_model",
        "ml",
        "retrieved_chunks",
        "conflicts",
    ]

    # 7. Exact 8-field wire serialization leaks zero proof metadata.
    wire = sample_ticket_draft.to_toir_payload()
    assert set(wire.keys()) == TOIR_WIRE_ALLOWED_KEYS
    for ref_entry in wire["references"]:
        assert set(ref_entry.keys()) == TOIR_REFERENCE_WIRE_ALLOWED_KEYS
        assert "verbatim_quote" not in ref_entry
        assert "chunk_id" not in ref_entry
        assert "document_sha256" not in ref_entry
        assert "index_version" not in ref_entry


def test_t_fsm_01_exact_16_states_and_reachability_from_idle() -> None:
    """T-FSM-01: Exact 16 canonical states (no AWAITING_CONFIRMATION) and all reachable from IDLE."""
    expected_states = {
        "IDLE",
        "SELECTED",
        "FETCHING_DIAGNOSIS",
        "NORMAL",
        "RECORDING_FAILURE",
        "DIAGNOSED_ANOMALY",
        "DRAFT_READY",
        "NEEDS_ACK",
        "INSUFFICIENT_EVIDENCE",
        "SUBMITTING",
        "SUBMITTED",
        "SUBMIT_FAILED",
        "SUBMIT_UNKNOWN",
        "SERVICE_ERROR",
        "CANCELLED",
        "CLOSED",
    }
    assert len(SessionState) == 16
    assert {state.value for state in SessionState} == expected_states
    assert not hasattr(SessionState, "AWAITING_CONFIRMATION")

    reachable = _bfs_reachable(SessionState.IDLE)
    assert reachable == set(SessionState)


def test_t_fsm_02_transition_targets_valid_and_canonical() -> None:
    """T-FSM-02: All ALLOWED_STATE_TRANSITIONS targets belong to SessionState and match canonical FSM 1:1."""
    expected_table: dict[SessionState, frozenset[SessionState]] = {
        SessionState.IDLE: frozenset({SessionState.SELECTED, SessionState.CLOSED}),
        SessionState.SELECTED: frozenset(
            {SessionState.SELECTED, SessionState.FETCHING_DIAGNOSIS, SessionState.CANCELLED, SessionState.CLOSED}
        ),
        SessionState.FETCHING_DIAGNOSIS: frozenset(
            {
                SessionState.NORMAL,
                SessionState.RECORDING_FAILURE,
                SessionState.DIAGNOSED_ANOMALY,
                SessionState.SERVICE_ERROR,
                SessionState.CANCELLED,
                SessionState.CLOSED,
            }
        ),
        SessionState.NORMAL: frozenset({SessionState.NORMAL, SessionState.CLOSED}),
        SessionState.RECORDING_FAILURE: frozenset({SessionState.RECORDING_FAILURE, SessionState.CLOSED}),
        SessionState.DIAGNOSED_ANOMALY: frozenset(
            {
                SessionState.DIAGNOSED_ANOMALY,
                SessionState.DRAFT_READY,
                SessionState.NEEDS_ACK,
                SessionState.INSUFFICIENT_EVIDENCE,
                SessionState.SERVICE_ERROR,
                SessionState.CANCELLED,
                SessionState.CLOSED,
            }
        ),
        SessionState.DRAFT_READY: frozenset(
            {
                SessionState.DRAFT_READY,
                SessionState.NEEDS_ACK,
                SessionState.SUBMITTING,
                SessionState.INSUFFICIENT_EVIDENCE,
                SessionState.CANCELLED,
                SessionState.CLOSED,
            }
        ),
        SessionState.NEEDS_ACK: frozenset(
            {
                SessionState.NEEDS_ACK,
                SessionState.DRAFT_READY,
                SessionState.SUBMITTING,
                SessionState.INSUFFICIENT_EVIDENCE,
                SessionState.CANCELLED,
                SessionState.CLOSED,
            }
        ),
        SessionState.INSUFFICIENT_EVIDENCE: frozenset(
            {SessionState.INSUFFICIENT_EVIDENCE, SessionState.CLOSED}
        ),
        SessionState.SUBMITTING: frozenset(
            {SessionState.SUBMITTED, SessionState.SUBMIT_FAILED, SessionState.SUBMIT_UNKNOWN}
        ),
        SessionState.SUBMITTED: frozenset({SessionState.SUBMITTED, SessionState.CLOSED}),
        SessionState.SUBMIT_FAILED: frozenset(
            {
                SessionState.SUBMIT_FAILED,
                SessionState.SUBMITTING,
                SessionState.DRAFT_READY,
                SessionState.NEEDS_ACK,
                SessionState.CLOSED,
            }
        ),
        SessionState.SUBMIT_UNKNOWN: frozenset({SessionState.SUBMIT_UNKNOWN, SessionState.CLOSED}),
        SessionState.SERVICE_ERROR: frozenset({SessionState.FETCHING_DIAGNOSIS, SessionState.CLOSED}),
        SessionState.CANCELLED: frozenset({SessionState.FETCHING_DIAGNOSIS, SessionState.CLOSED}),
        SessionState.CLOSED: frozenset(),
    }

    assert set(ALLOWED_STATE_TRANSITIONS.keys()) == set(SessionState)
    for src, targets in ALLOWED_STATE_TRANSITIONS.items():
        assert isinstance(src, SessionState)
        assert isinstance(targets, frozenset)
        assert all(isinstance(t, SessionState) for t in targets)
        assert targets == expected_table[src]

    with pytest.raises(TypeError):
        ALLOWED_STATE_TRANSITIONS[SessionState.IDLE] = frozenset()  # type: ignore[index]


def test_t_fsm_03_normal_never_reaches_draft_or_submit() -> None:
    """T-FSM-03: BFS proves NORMAL cannot reach DRAFT_READY, NEEDS_ACK, or SUBMITTING without context switch."""
    reachable = _bfs_reachable(SessionState.NORMAL)
    assert reachable.isdisjoint(
        {SessionState.DRAFT_READY, SessionState.NEEDS_ACK, SessionState.SUBMITTING}
    )


def test_t_fsm_04_recording_failure_allows_self_loop_and_blocks_draft_or_submit() -> None:
    """T-FSM-04: RECORDING_FAILURE allows read-only Q&A self-loop and never reaches draft/submit states."""
    assert is_transition_allowed(SessionState.RECORDING_FAILURE, SessionState.RECORDING_FAILURE)
    reachable = _bfs_reachable(SessionState.RECORDING_FAILURE)
    assert reachable.isdisjoint(
        {SessionState.DRAFT_READY, SessionState.NEEDS_ACK, SessionState.SUBMITTING}
    )


def test_t_fsm_05_followup_patch_and_confirm_transitions() -> None:
    """T-FSM-05: Follow-up chat, pre-ack draft edits, retry edits, and explicit confirmation transitions."""
    assert is_transition_allowed(SessionState.DRAFT_READY, SessionState.DRAFT_READY)
    assert is_transition_allowed(SessionState.DRAFT_READY, SessionState.SUBMITTING)
    assert is_transition_allowed(SessionState.NEEDS_ACK, SessionState.NEEDS_ACK)
    assert is_transition_allowed(SessionState.NEEDS_ACK, SessionState.DRAFT_READY)
    assert is_transition_allowed(SessionState.NEEDS_ACK, SessionState.SUBMITTING)
    assert is_transition_allowed(SessionState.SUBMIT_FAILED, SessionState.SUBMIT_FAILED)
    assert is_transition_allowed(SessionState.SUBMIT_FAILED, SessionState.NEEDS_ACK)
    assert is_transition_allowed(SessionState.SUBMIT_FAILED, SessionState.DRAFT_READY)


def test_t_fsm_06_selected_chat_diagnosis_and_cancellation() -> None:
    """T-FSM-06: SELECTED chat loop, diagnosis initiation, and active-turn cancellation transitions."""
    assert is_transition_allowed(SessionState.SELECTED, SessionState.SELECTED)
    assert is_transition_allowed(SessionState.SELECTED, SessionState.FETCHING_DIAGNOSIS)

    assert CANCELLABLE_STATES == frozenset(
        {
            SessionState.SELECTED,
            SessionState.FETCHING_DIAGNOSIS,
            SessionState.DIAGNOSED_ANOMALY,
            SessionState.DRAFT_READY,
            SessionState.NEEDS_ACK,
        }
    )
    for state in CANCELLABLE_STATES:
        assert is_transition_allowed(state, SessionState.CANCELLED)

    assert not is_transition_allowed(SessionState.SUBMITTING, SessionState.CANCELLED)
    assert is_transition_allowed(SessionState.CANCELLED, SessionState.FETCHING_DIAGNOSIS)
    assert is_transition_allowed(SessionState.SERVICE_ERROR, SessionState.FETCHING_DIAGNOSIS)


def test_t_fsm_07_submission_safety_and_context_switch_guards() -> None:
    """T-FSM-07: SUBMIT_FAILED retries; INSUFFICIENT_EVIDENCE & SUBMIT_UNKNOWN never submit; SUBMITTING locked."""
    assert is_transition_allowed(SessionState.SUBMIT_FAILED, SessionState.SUBMITTING)
    assert SessionState.SUBMITTING not in _bfs_reachable(SessionState.INSUFFICIENT_EVIDENCE)
    assert SessionState.SUBMITTING not in _bfs_reachable(SessionState.SUBMIT_UNKNOWN)

    assert not is_transition_allowed(SessionState.SUBMITTING, SessionState.CLOSED)
    assert not is_transition_allowed(SessionState.SUBMITTING, SessionState.SELECTED)
    assert not is_transition_allowed(SessionState.SUBMITTING, SessionState.SELECTED, context_switch=True)
    assert not is_transition_allowed(SessionState.CLOSED, SessionState.SELECTED, context_switch=True)

    for state in SessionState:
        if state in CONTEXT_SWITCH_FORBIDDEN_STATES:
            assert not is_transition_allowed(state, SessionState.SELECTED, context_switch=True)
        else:
            assert is_transition_allowed(state, SessionState.SELECTED, context_switch=True)


def test_t_sec_06_license_gate_blocks_banned_deps_and_oem_artifacts(tmp_path: Path) -> None:
    """T-SEC-06: License gate checks clean repo, 6 manual hashes, allows snowballstemmer, blocks banned items."""
    assert license_gate.run_gate(REPO_ROOT, check_git_history_flag=False) == []
    assert set(license_gate.OFFICIAL_OEM_SHA256S.keys()) == {m.sha256 for m in OFFICIAL_MANUALS}
    assert len(license_gate.OFFICIAL_OEM_SHA256S) == 6
    assert not license_gate.is_banned_package("snowballstemmer")
    assert license_gate.is_banned_package("PyMuPDF")
    assert license_gate.is_banned_package("pymupdf4llm")
    assert license_gate.is_banned_package("pymupdf-fonts")
    assert license_gate.is_banned_package("fitz")
    assert license_gate.is_banned_package("fitz-tools")
    assert license_gate.is_banned_package("reportlab")
    assert license_gate.is_banned_package("rapidocr-onnxruntime")
    assert license_gate.is_banned_package("rapidocr2")

    # Verify runtime requirements.txt contains only the 6 platform-neutral pinned packages without wheel hashes.
    req_lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(req_lines) == 6
    assert all("--hash=" not in line for line in req_lines)
    req_pkgs = {line.split("==", 1)[0].split("[", 1)[0].lower() for line in req_lines}
    assert req_pkgs == {
        "fastapi",
        "uvicorn",
        "pydantic",
        "pydantic-settings",
        "httpx",
        "snowballstemmer",
    }

    # Build a synthetic dirty workspace to confirm every gate rule fires.
    dirty = tmp_path / "dirty_repo"
    dirty.mkdir()
    (dirty / "requirements.txt").write_text(
        "fastapi==0.141.1\nsnowballstemmer==2.2.0\nPyMuPDF==1.27.2\nreportlab==5.1.2\n",
        encoding="utf-8",
    )
    (dirty / "pyproject.toml").write_text(
        '[project]\nname = "x"\ndependencies = ["rapidocr-onnxruntime>=1.0"]\n',
        encoding="utf-8",
    )
    (dirty / "bad_import.py").write_text("import fitz\n", encoding="utf-8")
    (dirty / "yamz-536_re_2016.pdf").write_bytes(b"%PDF-1.4\nplaceholder\n")
    (dirty / "oversized.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * (101 * 1024))
    (dirty / "ymz536_index.json").write_text("{}", encoding="utf-8")
    (dirty / "page1.webp").write_bytes(b"RIFF\x00\x00\x00\x00WEBP")
    (dirty / ".env").write_text("DM_TOKEN_SECRET=real-secret\n", encoding="utf-8")
    hash_target = dirty / "renamed_manual.bin"
    hash_target.write_bytes(b"simulated-protected-oem-manual-bytes")
    synthetic_sha = hashlib.sha256(hash_target.read_bytes()).hexdigest()

    findings = license_gate.check_working_tree(
        dirty,
        banned_sha256s={**license_gate.OFFICIAL_OEM_SHA256S, synthetic_sha: "SYNTHETIC-OEM"},
    )
    rules = {f.rule for f in findings}
    assert "BANNED_DEPENDENCY" in rules
    assert "BANNED_IMPORT" in rules
    assert "OEM_FILENAME" in rules
    assert "OVERSIZED_PDF" in rules
    assert "DERIVED_OEM_INDEX" in rules
    assert "BANNED_WEBP_ASSET" in rules
    assert "COMMITTED_ENV_FILE" in rules
    assert "OEM_PDF_SHA256" in rules
    assert not any("snowballstemmer" in f.detail.lower() for f in findings)

    # Verify targeted checks for wildcard package bans, AST imports under tests/, and derived JSON/JSONL indices.
    pymupdf4llm_findings = license_gate.check_blob(
        "requirements.txt", b"pymupdf4llm==0.0.17\n", source="unit"
    )
    assert {f.rule for f in pymupdf4llm_findings} == {"BANNED_DEPENDENCY"}

    rapidocr2_findings = license_gate.check_blob(
        "requirements.txt", b"rapidocr2==1.0.0\n", source="unit"
    )
    assert {f.rule for f in rapidocr2_findings} == {"BANNED_DEPENDENCY"}

    test_fitz_findings = license_gate.check_blob(
        "tests/test_bad_import.py", b"import fitz\n", source="unit"
    )
    assert {f.rule for f in test_fitz_findings} == {"BANNED_IMPORT"}

    test_pymupdf4llm_findings = license_gate.check_blob(
        "tests/test_bad_pymupdf.py", b"import pymupdf4llm\n", source="unit"
    )
    assert {f.rule for f in test_pymupdf4llm_findings} == {"BANNED_IMPORT"}

    for derived_name in ("yamz536_index.json", "yamz536_index.jsonl", "zmz409_index.jsonl"):
        derived_findings = license_gate.check_blob(derived_name, b"{}\n", source="unit")
        assert {f.rule for f in derived_findings} == {"DERIVED_OEM_INDEX"}


def test_t_sec_09_license_gate_scans_full_git_history(tmp_path: Path) -> None:
    """T-SEC-09: license_gate.py --check-git-history passes on current repo and catches deleted historical OEM blobs."""
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", str(REPO_ROOT / "scripts" / "license_gate.py"), "--check-git-history"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Create a temporary Git repo, commit an OEM-like file and a matching SHA blob, then delete both in commit #2.
    repo = tmp_path / "hist_repo"
    repo.mkdir()

    def git(*args: str) -> None:
        res = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr

    git("init")
    git("config", "user.name", "Test Runner")
    git("config", "user.email", "test@example.invalid")
    git("config", "core.autocrlf", "false")

    (repo / "keep.txt").write_text("clean baseline\n", encoding="utf-8")
    (repo / "ymz536_index.json").write_text('{"chunks": []}\n', encoding="utf-8")
    blob_payload = b"historical-protected-manual-payload"
    (repo / "renamed.bin").write_bytes(blob_payload)
    historical_sha = hashlib.sha256(blob_payload).hexdigest()

    git("add", ".")
    git("commit", "-m", "add temporary restricted artifacts")

    # Remove the restricted files in a subsequent commit so the working tree is clean.
    (repo / "ymz536_index.json").unlink()
    (repo / "renamed.bin").unlink()
    git("add", "-A")
    git("commit", "-m", "remove restricted artifacts from HEAD")

    custom_hashes = {**license_gate.OFFICIAL_OEM_SHA256S, historical_sha: "HIST-OEM"}
    assert license_gate.check_working_tree(repo, banned_sha256s=custom_hashes) == []

    history_findings = license_gate.check_git_history(repo, banned_sha256s=custom_hashes)
    history_rules = {f.rule for f in history_findings}
    assert "DERIVED_OEM_INDEX" in history_rules
    assert "OEM_PDF_SHA256" in history_rules
