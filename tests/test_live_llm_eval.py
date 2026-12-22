from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import eval_metrics, live_llm_eval


def test_live_llm_eval_loopback_smoke_end_to_end() -> None:
    report = live_llm_eval.run_live_llm_eval(loopback_smoke=True)

    assert report["status"] == "loopback_smoke"
    assert report["total"] == 5
    assert report["passed"] == 5
    assert report["pass_rate_pct"] == 100.0
    assert report["json_valid_count"] == 5
    assert report["p50_latency_ms"] >= 0.0
    assert report["p95_latency_ms"] >= report["p50_latency_ms"]

    md = live_llm_eval.render_markdown(report)
    assert "loopback_smoke" in md
    assert "5/5 (100.0%)" in md


def test_live_llm_eval_requires_endpoint_without_loopback_smoke() -> None:
    with pytest.raises(ValueError, match="loopback-smoke"):
        live_llm_eval.run_live_llm_eval()


def test_eval_metrics_integrates_live_llm_report(tmp_path: Path) -> None:
    live_report = live_llm_eval.run_live_llm_eval(loopback_smoke=True)
    report_path = tmp_path / "live_report.json"
    report_path.write_text(json.dumps(live_report, ensure_ascii=False), encoding="utf-8")

    full_report = eval_metrics.run_eval(live_llm_report=report_path)
    assert full_report["live_llm_eval"]["status"] == "loopback_smoke"
    assert full_report["live_llm_eval"]["passed"] == 5

    md = eval_metrics.render_markdown(full_report)
    assert "Live LLM-in-the-loop eval" in md
    assert "5/5" in md
    assert "100.0%" in md
