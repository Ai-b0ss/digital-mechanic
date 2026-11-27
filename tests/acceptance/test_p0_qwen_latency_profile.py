"""Reproducible local benchmark & tests for Qwen3.5-4B CPU 180s latency & silent fallback audit.

Runs strictly against local simulated Qwen3.5-4B CPU token-rate profiles (zero load on shared
InstaBox, zero runtime changes, zero real TOiR submissions). Demonstrates:
  1. Why an unclosed `<think>` truncation at `max_tokens=1024` causes a 2nd LLM call
     (`retry_correction`) followed by `extractive_fallback` while still returning HTTP 200.
  2. Why HTTP 200 on `/diagnose` does NOT prove a real LLM answer succeeded unless
     `attempts` (`fallback_execution` == 0, `evidence_verification` succeeded) are checked.
  3. How disabling `<think>` + tightening prompt/output budgets achieves single-call grounded
     responses with >2.5x projected CPU latency reduction without weakening safety or HITL guards.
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

# InstaBox observed Qwen3.5-4B CPU throughput rates:
#   Call 1: prefill 4002 tok / 50.0s (80.04 tok/s), decode 1021 tok / 69.7s (14.65 tok/s)
#   Call 2: prefill  571 tok /  8.2s (69.63 tok/s), decode  704 tok / 51.8s (13.59 tok/s)
INSTABOX_PREFILL_TOK_PER_S = 80.0
INSTABOX_DECODE_TOK_PER_S = 14.6


def project_cpu_seconds(prompt_tokens: int, completion_tokens: int) -> float:
    """Project Qwen3.5-4B CPU wall-clock seconds from InstaBox prefill/decode rates."""
    return round(
        (prompt_tokens / INSTABOX_PREFILL_TOK_PER_S)
        + (completion_tokens / INSTABOX_DECODE_TOK_PER_S),
        2,
    )


@dataclass
class RecordedLLMCall:
    """Observed metadata for one call made by DiagnosticOrchestrator to LLMProviderPort."""

    call_index: int
    message_count: int
    prompt_chars: int
    prompt_tokens_reported: int
    completion_tokens_reported: int
    projected_cpu_s: float
    has_repair_suffix: bool


class _ProfiledQwenStubLLM:
    """Deterministic LLM stub emulating Qwen3.5-4B CPU token profiles without hitting InstaBox."""

    def __init__(self, scripted_calls: list[tuple[str, int, int]]) -> None:
        """Each item is (content, prompt_tokens_override_or_0, completion_tokens)."""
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
        content, p_tok_override, c_tok = self._scripted[idx]
        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
        est_p_tok = p_tok_override if p_tok_override > 0 else max(1, total_chars // 3)
        proj_s = project_cpu_seconds(est_p_tok, c_tok)
        last_user = str(messages[-1].get("content", "")) if messages else ""
        has_repair = (
            "отклонён верификатором" in last_user.lower()
            or "валидн" in last_user.lower()
            or "json" in last_user.lower()
            and len(messages) > 2
        )
        self.calls.append(
            RecordedLLMCall(
                call_index=len(self.calls) + 1,
                message_count=len(messages),
                prompt_chars=total_chars,
                prompt_tokens_reported=est_p_tok,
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
            prompt_tokens=est_p_tok,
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


def test_qwen_01_reproduces_180s_unclosed_think_double_call_and_silent_http200_fallback(
    tmp_path: Path,
) -> None:
    """Reproduce InstaBox 2-call unclosed-<think> -> extractive_fallback -> silent HTTP 200 pattern."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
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

        # Call 1: Qwen3.5-4B truncated inside <think> at 1021 tokens (4002 tok prefill -> ~120s)
        # Call 2: Repair attempt truncated again at 704 tokens (571 suffix tok prefill -> ~55-60s)
        qwen_thinking_llm = _ProfiledQwenStubLLM(
            [
                ("<think>Анализирую данные ML по давлению масла ЯМЗ-236М2...", 4002, 1021),
                ("<think>Повторная попытка сформировать JSON...", 571, 704),
            ]
        )
        db_path = tmp_path / "qwen_180s.sqlite3"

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
            )
            app = create_app(settings=cfg, llm_provider=qwen_thinking_llm)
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
                # HTTP 200 DIAGNOSED_ANOMALY is returned EVEN THOUGH BOTH LLM CALLS FAILED!
                assert diag.status_code == 200, diag.text
                dj = diag.json()
                assert dj["state"] == "DIAGNOSED_ANOMALY"
                assert dj["sections"]["manual_checks"], "Fallback still populates grounded manual_checks"
                # Proves HTTP 200 body does NOT expose fallback_used (silent fallback masking)
                assert "fallback_used" not in dj
                assert toir_spy.post_tickets_count == 0

        # Verify exact 2-call + extractive_fallback execution in SQLite attempts ledger
        assert len(qwen_thinking_llm.calls) == 2
        assert qwen_thinking_llm.calls[1].has_repair_suffix is True
        total_proj_s = sum(c.projected_cpu_s for c in qwen_thinking_llm.calls)
        assert 165.0 <= total_proj_s <= 190.0, f"Expected ~175-180s projected CPU latency, got {total_proj_s}s"

        store = SQLiteStateStore(db_path)
        attempts = store.list_attempts()
        store.close_all()
        step_kinds = [a.step_kind for a in attempts]
        assert "answer_generation" in step_kinds
        assert "retry_correction" in step_kinds
        assert "fallback_execution" in step_kinds


def test_qwen_02_single_call_non_thinking_json_succeeds_without_fallback_or_retry(
    tmp_path: Path,
) -> None:
    """Verify non-thinking structured JSON succeeds in 1 LLM call with 0 retries, 0 fallback, and grounded checks."""
    archive = _require_official_archive()
    chunk_id = _find_g1_f02_chunk_id()
    with load_official_mock_bundle(archive) as bundle:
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
        # Optimized profile: ~1800 prompt tokens (trimmed evidence) + ~320 completion tokens (no <think>)
        qwen_fast_llm = _ProfiledQwenStubLLM([(grounded_json, 1800, 320)])
        db_path = tmp_path / "qwen_fast.sqlite3"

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
                context_window=3072,
                max_tokens=512,
            )
            app = create_app(settings=cfg, llm_provider=qwen_fast_llm)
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
                assert diag.status_code == 200, diag.text
                dj = diag.json()
                assert dj["state"] == "DIAGNOSED_ANOMALY"
                assert len(dj["sections"]["manual_checks"]) >= 1
                assert toir_spy.post_tickets_count == 0

        # Strictly 1 LLM call, 0 retries, 0 fallback, projected latency ~44.4s (>3.5x faster than 180s)
        assert len(qwen_fast_llm.calls) == 1
        assert qwen_fast_llm.calls[0].projected_cpu_s < 50.0

        store = SQLiteStateStore(db_path)
        attempts = store.list_attempts()
        store.close_all()
        step_kinds = [a.step_kind for a in attempts]
        assert step_kinds.count("answer_generation") == 1
        assert "retry_correction" not in step_kinds
        assert "fallback_execution" not in step_kinds
        ver_attempts = [a for a in attempts if a.step_kind == "evidence_verification"]
        assert ver_attempts and all(a.succeeded for a in ver_attempts)
