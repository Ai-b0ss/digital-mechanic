"""Tests for scripts/eval_metrics.py reproducible quantitative evaluation suite."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.eval_metrics import render_markdown, run_eval

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_eval_metrics_deterministic_gates_pass_on_fixtures() -> None:
    """All policy, audio fail-closed, tool-security, and GroundingVerifier gates pass 100% on fixtures."""
    report = run_eval(REPO_ROOT / "fixtures" / "index")

    assert report["schema_version"] == "1.0.0"
    assert report["policy_and_audio_gates"]["passed"] == report["policy_and_audio_gates"]["total"]
    assert report["policy_and_audio_gates"]["failed_ids"] == []

    assert report["tool_security_gates"]["passed"] == report["tool_security_gates"]["total"]
    assert report["tool_security_gates"]["failed_ids"] == []

    assert report["grounding_verifier_gates"]["passed"] == report["grounding_verifier_gates"]["total"]
    assert report["grounding_verifier_gates"]["failed_ids"] == []

    corpus = report["corpus_retrieval"]
    assert corpus["mechanic_acceptance_22"]["cross_engine_leaks"] == 0
    assert corpus["holdout_20"]["cross_engine_leaks"] == 0
    assert corpus["fault_grounding_probes"]["cross_engine_leaks"] == 0


def test_eval_metrics_cli_json_and_markdown_outputs() -> None:
    """CLI exits 0 and emits valid JSON and Markdown without raw manual excerpts."""
    proc_json = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "scripts/eval_metrics.py", "--stdout-format", "json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_json.returncode == 0, proc_json.stderr
    parsed = json.loads(proc_json.stdout)
    assert parsed["policy_and_audio_gates"]["pass_rate_pct"] == 100.0
    assert parsed["tool_security_gates"]["pass_rate_pct"] == 100.0
    assert parsed["grounding_verifier_gates"]["pass_rate_pct"] == 100.0

    md = render_markdown(parsed)
    assert "| Метрика | Контур | Результат | Доля |" in md
    assert "agent/policy.py" in md
    assert "GroundingVerifier" in md
