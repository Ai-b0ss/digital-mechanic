from __future__ import annotations

from typing import Any

from scripts import eval_metrics


def test_run_eval_declares_live_llm_eval_not_run() -> None:
    report = eval_metrics.run_eval()
    assert report["live_llm_eval"] == {
        "status": "not_run",
        "reason": "offline_deterministic_eval",
    }


def test_render_markdown_includes_exact_page_recall_and_live_llm_eval() -> None:
    report = eval_metrics.run_eval()
    markdown = eval_metrics.render_markdown(report)

    assert "Holdout exact physical page recall@6" in markdown
    assert "Live LLM-in-the-loop eval" in markdown
    assert "Не запускался (офлайн-контур)" in markdown
    assert "not_run" in markdown

    holdout: dict[str, Any] = report["corpus_retrieval"]["holdout_20"]
    hits = holdout.get("exact_page_hits", holdout.get("exact_physical_page_hits"))
    total = holdout.get(
        "exact_page_eval_total",
        holdout.get("exact_page_total", holdout.get("exact_physical_page_total")),
    )
    assert hits is not None
    assert total is not None
    assert f"{hits}/{total}" in markdown


def test_render_markdown_supports_exact_physical_page_keys_fallback() -> None:
    report = eval_metrics.run_eval()
    holdout: dict[str, Any] = dict(report["corpus_retrieval"]["holdout_20"])
    for key in ("exact_page_hits", "exact_page_eval_total", "exact_page_total", "exact_page_pct"):
        holdout.pop(key, None)
    holdout["exact_physical_page_hits"] = 8
    holdout["exact_physical_page_total"] = 19
    holdout["exact_physical_page_pct"] = 42.1

    patched_report: dict[str, Any] = {
        **report,
        "corpus_retrieval": {
            **report["corpus_retrieval"],
            "holdout_20": holdout,
        },
    }
    markdown = eval_metrics.render_markdown(patched_report)

    assert "Holdout exact physical page recall@6" in markdown
    assert "8/19" in markdown
    assert "42.1%" in markdown
