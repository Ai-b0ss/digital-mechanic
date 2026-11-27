"""Reproducible local benchmark & regression tests for Qwen3.5-4B CPU latency & silent fallback.

Runs strictly against local simulated Qwen3.5-4B CPU token-rate profiles (zero load on shared
InstaBox, zero runtime changes, zero real TOiR submissions).

Observed InstaBox ground truth (`enable_thinking=false` already active on server):
  - G1 F02 (180s total):
      Call 1 (`answer_generation`): 4002 total prompt (4002 KV-prefill) / 1021 completion -> 119.70s,
      followed by `evidence_verification` FAILED (`NON_ACTIONABLE_ITEM`).
      Call 2 (`retry_correction`):  4057 total prompt (571 recalculated KV-suffix) / 704 completion -> 60.09s,
      followed by `evidence_verification` FAILED (`NON_ACTIONABLE_ITEM`).
      Fallback (`fallback_execution`): succeeded -> `HTTP 200 DIAGNOSED_ANOMALY` (no `fallback_used` in HTTP body).
  - G1 F05 (157s total):
      Call 1: 4007 / 795 (106.36s) -> verifier FAILED (`UNAPPLICABLE_PROCEDURE,MISSING_REQUIRED_CONDITION`).
      Call 2: 4068 / 580 (50.76s) -> verifier PASS (no fallback).

All wall-clock numbers in this module are synthetic token-rate projections, NOT live Qwen measurements.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.api import create_app
from backend.state_store import SQLiteStateStore
from config.settings import Settings
from contracts.models import LLMResponse
from tests.acceptance.p0_harness import (
    DEFAULT_FIXTURE_INDEX_DIR,
    OfficialMockBundle,
    PhysicalMockMLWrapper,
    PhysicalMockTOiRWrapper,
    discover_official_archive_path,
    load_official_mock_apps,
    load_official_mock_bundle,
    run_local_uvicorn,
)

# InstaBox observed Qwen3.5-4B CPU throughput rates (prefill vs decode):
#   Call 1: 4002 KV-prefill tok / 50.0s (~80.0 tok/s), 1021 decode tok / 69.7s (~14.6 tok/s)
#   Call 2:  571 KV-suffix tok /  8.2s (~69.6 tok/s),  704 decode tok / 51.8s (~13.6 tok/s)
INSTABOX_PREFILL_TOK_PER_S = 80.0
INSTABOX_DECODE_TOK_PER_S = 14.6


def project_cpu_seconds(kv_prefill_tokens: int, completion_tokens: int) -> float:
    """Synthetic token-rate projection (NOT a live Qwen measurement) using KV-prefill & decode tokens."""
    return round(
        (kv_prefill_tokens / INSTABOX_PREFILL_TOK_PER_S)
        + (completion_tokens / INSTABOX_DECODE_TOK_PER_S),
        2,
    )


@dataclass
class RecordedLLMCall:
    """Observed metadata for one call made by DiagnosticOrchestrator to LLMProviderPort."""

    call_index: int
    message_count: int
    prompt_chars: int
    total_prompt_tokens: int
    kv_prefill_tokens: int
    completion_tokens_reported: int
    projected_cpu_s: float
    has_repair_suffix: bool


class _ProfiledQwenStubLLM:
    """Deterministic LLM stub emulating Qwen3.5-4B CPU token profiles without hitting InstaBox."""

    def __init__(self, scripted_calls: list[tuple[str, int, int, int]]) -> None:
        """Each item is (content, total_prompt_tokens, kv_prefill_tokens, completion_tokens)."""
        self._scripted = list(scripted_calls)
        self.calls: list[RecordedLLMCall] = []

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: float,
        *,
        correlation_id: str,
    ) -> LLMResponse:
        idx = min(len(self.calls), len(self._scripted) - 1)
        content, total_p_tok, kv_prefill_tok, c_tok = self._scripted[idx]
        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
        est_total_p = total_p_tok if total_p_tok > 0 else max(1, total_chars // 3)
        est_kv_p = kv_prefill_tok if kv_prefill_tok > 0 else est_total_p
        proj_s = project_cpu_seconds(est_kv_p, c_tok)
        last_user = str(messages[-1].get("content", "")) if messages else ""
        has_repair = len(messages) > 2 and (
            "отклонён верификатором" in last_user.lower()
            or "валидн" in last_user.lower()
            or "json" in last_user.lower()
        )
        self.calls.append(
            RecordedLLMCall(
                call_index=len(self.calls) + 1,
                message_count=len(messages),
                prompt_chars=total_chars,
                total_prompt_tokens=est_total_p,
                kv_prefill_tokens=est_kv_p,
                completion_tokens_reported=c_tok,
                projected_cpu_s=proj_s,
                has_repair_suffix=has_repair,
            )
        )
        return LLMResponse(
            content=content,
            tool_calls=[],
            provider="openai_compat",
            model="qwen3.5-4b-cpu-profile",
            prompt_tokens=est_total_p,
            completion_tokens=c_tok,
            usage_source="provider_observed",
            latency_ms=round(proj_s * 1000.0, 1),
            finish_reason="length" if c_tok >= 1020 else "stop",
            correlation_id=correlation_id,
        )

    def provider_metadata(self) -> dict[str, Any]:
        return {"provider": "openai_compat", "model": "qwen3.5-4b-cpu-profile"}


def _require_official_archive() -> Path:
    archive = discover_official_archive_path()
    if archive is None:
        pytest.skip("BLOCKED: Official archive not found. Set DM_OFFICIAL_ARCHIVE_PATH.")
    return archive


def _make_settings(
    *,
    tmp_dir: Path,
    bundle: OfficialMockBundle,
    ml_url: str,
    toir_url: str,
    db_path: Path,
    context_window: int = 8192,
    max_tokens: int = 1024,
) -> Settings:
    return Settings(
        _env_file=None,
        dm_ml_api_url=ml_url,
        dm_toir_api_url=toir_url,
        dm_vehicles_path=str(bundle.vehicles_path),
        dm_fault_types_path=str(bundle.fault_types_path),
        dm_index_dir=str(DEFAULT_FIXTURE_INDEX_DIR),
        dm_sqlite_path=str(db_path),
        dm_llm_provider="stub",
        dm_llm_context_window=context_window,
        dm_llm_max_tokens=max_tokens,
        dm_rate_limit_per_min=5000,
    )


def _start_chat(client: httpx.Client) -> tuple[str, dict[str, str]]:
    resp = client.post("/api/v1/chats")
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return str(body["chat_id"]), {"X-Chat-Token": str(body["chat_token"])}


def _find_g1_f02_chunk_id() -> str:
    chunks_path = DEFAULT_FIXTURE_INDEX_DIR / "snapshots" / "fixture_v1" / "chunks.jsonl"
    with chunks_path.open(encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            if obj.get("document_id") == "G1-YAMZ236M2-OP" and obj.get("pdf_page") == 7:
                return str(obj["chunk_id"])
    raise AssertionError("Expected G1-YAMZ236M2-OP p.7 chunk in fixtures/index")


def _run_g1_f02_profile(
    *,
    tmp_path: Path,
    bundle: OfficialMockBundle,
    llm: _ProfiledQwenStubLLM,
    db_name: str,
    context_window: int = 8192,
    max_tokens: int = 1024,
) -> tuple[httpx.Response, list[Any], int]:
    g1_pair = next(e for e in bundle.expectations if e.engine_group == "G1")
    ml_mod, toir_mod = load_official_mock_apps(bundle)
    ml_spy = PhysicalMockMLWrapper(ml_mod.app)
    toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

    ml_spy.set_override(
        g1_pair.vehicle_id,
        g1_pair.session_id,
        {
            "vehicle_id": g1_pair.vehicle_id,
            "session_id": g1_pair.session_id,
            "status": "anomaly",
            "anomaly_type": "F02",
            "anomaly_title": "Низкое давление масла",
            "anomaly_score": 0.78,
            "confidence": 0.86,
            "signal_quality": "good",
            "description": "Признак снижения давления масла в системе смазки двигателя.",
            "model_version": "mock-v1",
        },
    )

    db_path = tmp_path / db_name
    with (
        run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
        run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
    ):
        cfg = _make_settings(
            tmp_dir=tmp_path,
            bundle=bundle,
            ml_url=ml_url,
            toir_url=toir_url,
            db_path=db_path,
            context_window=context_window,
            max_tokens=max_tokens,
        )
        app = create_app(settings=cfg, llm_provider=llm)
        with (
            run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
            httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
        ):
            cid, hdr = _start_chat(client)
            assert client.post(
                f"/api/v1/chats/{cid}/select",
                json={"vehicle_id": g1_pair.vehicle_id, "session_id": g1_pair.session_id},
                headers=hdr,
            ).status_code == 200
            diag = client.post(f"/api/v1/chats/{cid}/diagnose", headers=hdr)

    store = SQLiteStateStore(db_path)
    attempts = store.list_attempts()
    store.close_all()
    return diag, attempts, toir_spy.post_tickets_count


def test_qwen_01_observed_non_actionable_item_double_call_and_silent_http200_fallback(
    tmp_path: Path,
) -> None:
    """Reproduce ACTUAL InstaBox G1 F02 failure: valid JSON -> NON_ACTIONABLE_ITEM x2 -> fallback -> HTTP 200."""
    archive = _require_official_archive()
    chunk_id = _find_g1_f02_chunk_id()
    # Non-actionable descriptive statement (missing concrete imperative inspection action verb)
    non_actionable_json = json.dumps(
        {
            "summary": "Обнаружен признак снижения давления масла в системе смазки ЯМЗ-236М2.",
            "manual_checks": [
                {
                    "text": "Давление масла в системе смазки ЯМЗ-236М2 составляет 4,0–7 кгс/см².",
                    "chunk_ids": [chunk_id],
                }
            ],
            "manual_repair_actions": [],
            "engineering_hypotheses": [],
            "limitations": [],
            "cited_chunk_ids": [chunk_id],
        },
        ensure_ascii=False,
    )

    # InstaBox observed token counts (distinguishing total_prompt_tokens vs KV-recalculated prefill suffix):
    #   Call 1: total_prompt=4002, kv_prefill=4002, completion=1021
    #   Call 2: total_prompt=4057, kv_prefill=571,  completion=704
    llm = _ProfiledQwenStubLLM(
        [
            (non_actionable_json, 4002, 4002, 1021),
            (non_actionable_json, 4057, 571, 704),
        ]
    )

    with load_official_mock_bundle(archive) as bundle:
        diag, attempts, toir_posts = _run_g1_f02_profile(
            tmp_path=tmp_path,
            bundle=bundle,
            llm=llm,
            db_name="qwen_non_actionable.sqlite3",
        )

    assert diag.status_code == 200, diag.text
    dj = diag.json()
    assert dj["state"] == "DIAGNOSED_ANOMALY"
    assert dj["sections"]["manual_checks"], "Extractive fallback populates grounded manual_checks"
    assert "fallback_used" not in dj, "HTTP 200 body currently masks fallback_used"
    assert toir_posts == 0

    assert len(llm.calls) == 2
    assert llm.calls[0].total_prompt_tokens == 4002 and llm.calls[0].kv_prefill_tokens == 4002
    assert llm.calls[1].total_prompt_tokens == 4057 and llm.calls[1].kv_prefill_tokens == 571
    assert llm.calls[1].has_repair_suffix is True

    # Confirm exact observed verifier failure code NON_ACTIONABLE_ITEM on both LLM attempts + fallback
    ver_attempts = [a for a in attempts if a.step_kind == "evidence_verification"]
    failed_ver = [a for a in ver_attempts if not a.succeeded]
    assert len(failed_ver) == 2
    assert all(a.error_code and "NON_ACTIONABLE_ITEM" in a.error_code for a in failed_ver), (
        f"Expected NON_ACTIONABLE_ITEM on both failed verifications, got {[a.error_code for a in failed_ver]}"
    )
    step_kinds = [a.step_kind for a in attempts]
    assert "answer_generation" in step_kinds
    assert "retry_correction" in step_kinds
    assert "fallback_execution" in step_kinds


def test_qwen_02_synthetic_unclosed_think_regression_double_call_and_fallback(
    tmp_path: Path,
) -> None:
    """Separate synthetic regression for unclosed <think> truncation (NOT the observed InstaBox cause)."""
    archive = _require_official_archive()
    llm = _ProfiledQwenStubLLM(
        [
            ("<think>Анализирую данные ML по давлению масла ЯМЗ-236М2...", 4002, 4002, 1021),
            ("<think>Повторная попытка сформировать JSON...", 4057, 571, 704),
        ]
    )

    with load_official_mock_bundle(archive) as bundle:
        diag, attempts, toir_posts = _run_g1_f02_profile(
            tmp_path=tmp_path,
            bundle=bundle,
            llm=llm,
            db_name="qwen_unclosed_think_synth.sqlite3",
        )

    assert diag.status_code == 200
    assert diag.json()["state"] == "DIAGNOSED_ANOMALY"
    assert toir_posts == 0
    assert len(llm.calls) == 2
    step_kinds = [a.step_kind for a in attempts]
    assert "retry_correction" in step_kinds
    assert "fallback_execution" in step_kinds


def test_qwen_03_single_call_actionable_json_succeeds_without_fallback_or_retry(
    tmp_path: Path,
) -> None:
    """Verify concrete actionable JSON succeeds in 1 LLM call with 0 retries, 0 fallback, and verifier PASS."""
    archive = _require_official_archive()
    chunk_id = _find_g1_f02_chunk_id()
    grounded_json = json.dumps(
        {
            "summary": (
                "По данным ML зафиксировано подозрение на низкое давление масла (F02) "
                "на двигателе ЯМЗ-236М2; требуется проверка давления по руководству."
            ),
            "manual_checks": [
                {
                    "text": (
                        "На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки: "
                        "на номинальной частоте вращения давление составляет 4,0–7 кгс/см², "
                        "на минимальной частоте холостого хода не менее 1,0 кгс/см²."
                    ),
                    "chunk_ids": [chunk_id],
                }
            ],
            "manual_repair_actions": [],
            "engineering_hypotheses": [],
            "limitations": [],
            "cited_chunk_ids": [chunk_id],
        },
        ensure_ascii=False,
    )
    # Synthetic projection profile (NOT a live Qwen measurement)
    llm = _ProfiledQwenStubLLM([(grounded_json, 1800, 1800, 320)])

    with load_official_mock_bundle(archive) as bundle:
        diag, attempts, toir_posts = _run_g1_f02_profile(
            tmp_path=tmp_path,
            bundle=bundle,
            llm=llm,
            db_name="qwen_actionable_1call.sqlite3",
            context_window=3072,
            max_tokens=512,
        )

    assert diag.status_code == 200, diag.text
    dj = diag.json()
    assert dj["state"] == "DIAGNOSED_ANOMALY"
    assert len(dj["sections"]["manual_checks"]) >= 1
    assert toir_posts == 0
    assert len(llm.calls) == 1

    step_kinds = [a.step_kind for a in attempts]
    assert step_kinds.count("answer_generation") == 1
    assert "retry_correction" not in step_kinds
    assert "fallback_execution" not in step_kinds
    ver_attempts = [a for a in attempts if a.step_kind == "evidence_verification"]
    assert ver_attempts and all(a.succeeded for a in ver_attempts)
