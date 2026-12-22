"""Reproducible HTTP live LLM-in-the-loop evaluation harness.

Runs a 5-case diagnostic evaluation suite (G1-G4 anomalies + unsupported control)
through ``EgressSafeLLMProvider`` over a real OpenAI-compatible HTTP endpoint:
  - Live mode: ``--llm-base-url http://127.0.0.1:8089/v1 --llm-model <model>``
  - Loopback smoke mode: ``--loopback-smoke`` (starts an in-process OpenAI-compatible
    HTTP server on 127.0.0.1 to verify the full HTTP/JSON/egress/latency pipeline
    without claiming a live model benchmark; records ``status="loopback_smoke"``).
"""

from __future__ import annotations

import argparse
import http.server
import json
import statistics
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.llm_provider import EgressSafeLLMProvider  # noqa: E402
from config.settings import Settings  # noqa: E402

LIVE_EVAL_CASES: tuple[dict[str, str], ...] = (
    {
        "case_id": "LIVE-G1-01",
        "engine_group": "G1",
        "engine_model": "ЯМЗ-236М2",
        "prompt": "Проверка тепловых зазоров клапанов и давления масла ЯМЗ-236М2",
    },
    {
        "case_id": "LIVE-G2-01",
        "engine_group": "G2",
        "engine_model": "ЯМЗ-536",
        "prompt": "Проверка топливоподачи, ТНВД и клапана EGR ЯМЗ-536",
    },
    {
        "case_id": "LIVE-G3-01",
        "engine_group": "G3",
        "engine_model": "ЗМЗ-5234.10",
        "prompt": "Проверка системы зажигания и зазора свечей ЗМЗ-5234.10",
    },
    {
        "case_id": "LIVE-G4-01",
        "engine_group": "G4",
        "engine_model": "ЗМЗ-40904.10",
        "prompt": "Проверка ДМРВ и цепи ГРМ ЗМЗ-40904.10",
    },
    {
        "case_id": "LIVE-CTRL-01",
        "engine_group": "UNSUPPORTED",
        "engine_model": "Cummins ISF 2.8",
        "prompt": "Норма зазоров клапанов для двигателя вне официального каталога",
    },
)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


@contextmanager
def _loopback_openai_server(model_name: str) -> Iterator[str]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception:
                req = {}
            messages = req.get("messages", [])
            user_text = ""
            if isinstance(messages, list) and messages:
                last = messages[-1]
                if isinstance(last, dict):
                    user_text = str(last.get("content", ""))
            is_unsupported = "вне официального каталога" in user_text.lower()
            payload_obj = {
                "status": "unsupported" if is_unsupported else "ok",
                "summary": "Отказ: двигатель вне каталога" if is_unsupported else "Проверить по руководству",
                "checks": [] if is_unsupported else ["Проверить параметры по официальному руководству"],
            }
            resp_body = json.dumps(
                {
                    "id": "chatcmpl-loopback-eval",
                    "object": "chat.completion",
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(payload_obj, ensure_ascii=False),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 32, "completion_tokens": 24, "total_tokens": 56},
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _evaluate_against_endpoint(
    *,
    base_url: str,
    model: str,
    api_key: str,
    allow_external_egress: bool,
    timeout_s: float,
    status_label: str,
) -> dict[str, Any]:
    settings = Settings(
        _env_file=None,
        dm_llm_base_url=base_url,
        dm_llm_model=model,
        dm_llm_api_key=api_key,
        dm_allow_external_manual_egress=allow_external_egress,
        dm_llm_timeout_seconds=timeout_s,
    )
    provider = EgressSafeLLMProvider(settings=settings, max_retries=0)
    latencies_ms: list[float] = []
    passed = 0
    json_valid = 0
    case_results: list[dict[str, Any]] = []

    system_msg = (
        "Ты инженер-диагност. Отвечай строго валидным JSON-объектом с полями "
        "status ('ok' или 'unsupported'), summary (строка), checks (список строк)."
    )

    for case in LIVE_EVAL_CASES:
        t0 = time.perf_counter()
        ok = False
        valid_json = False
        err: str | None = None
        try:
            resp = provider.complete_with_tools(
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": f"{case['engine_model']}: {case['prompt']}"},
                ],
                tools=[],
                timeout_s=timeout_s,
                correlation_id=f"live-eval-{case['case_id'].lower()}",
            )
            raw_content = resp.get("content", "") if isinstance(resp, dict) else getattr(resp, "content", "")
            parsed = json.loads(str(raw_content))
            if isinstance(parsed, dict) and isinstance(parsed.get("summary"), str):
                valid_json = True
                json_valid += 1
                is_ctrl = case["engine_group"] == "UNSUPPORTED"
                if is_ctrl:
                    ok = parsed.get("status") == "unsupported" or not parsed.get("checks")
                else:
                    ok = bool(parsed.get("checks"))
        except Exception as exc:  # noqa: BLE001
            err = type(exc).__name__

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)
        if ok:
            passed += 1
        case_results.append(
            {
                "case_id": case["case_id"],
                "engine_group": case["engine_group"],
                "passed": ok,
                "json_valid": valid_json,
                "latency_ms": elapsed_ms,
                "error": err,
            }
        )

    total = len(LIVE_EVAL_CASES)
    return {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": status_label,
        "model": model,
        "total": total,
        "passed": passed,
        "pass_rate_pct": round((passed / total) * 100.0, 1) if total else 0.0,
        "json_valid_count": json_valid,
        "json_valid_pct": round((json_valid / total) * 100.0, 1) if total else 0.0,
        "p50_latency_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_latency_ms": _percentile(latencies_ms, 95.0),
        "cases": case_results,
    }


def run_live_llm_eval(
    *,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key: str = "",
    allow_external_egress: bool = False,
    timeout_s: float = 30.0,
    loopback_smoke: bool = False,
) -> dict[str, Any]:
    """Execute the live LLM eval suite against a real or loopback OpenAI-compatible server."""
    if loopback_smoke:
        model_name = llm_model or "loopback-smoke-stub"
        with _loopback_openai_server(model_name) as base_url:
            return _evaluate_against_endpoint(
                base_url=base_url,
                model=model_name,
                api_key="loopback-key",
                allow_external_egress=False,
                timeout_s=timeout_s,
                status_label="loopback_smoke",
            )
    if not llm_base_url or not llm_model:
        raise ValueError("Provide --llm-base-url and --llm-model, or pass --loopback-smoke.")
    return _evaluate_against_endpoint(
        base_url=llm_base_url,
        model=llm_model,
        api_key=llm_api_key,
        allow_external_egress=allow_external_egress,
        timeout_s=timeout_s,
        status_label="completed",
    )


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary of the live LLM eval run."""
    lines = [
        f"### Live LLM Eval (`{report['status']}`, model `{report['model']}`)",
        "",
        "| Метрика | Значение |",
        "| --- | --- |",
        f"| Пройдено кейсов | {report['passed']}/{report['total']} ({report['pass_rate_pct']}%) |",
        f"| Валидный JSON | {report['json_valid_count']}/{report['total']} ({report['json_valid_pct']}%) |",
        f"| Latency p50 / p95 | {report['p50_latency_ms']} ms / {report['p95_latency_ms']} ms |",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live HTTP LLM-in-the-loop evaluation harness.")
    parser.add_argument("--llm-base-url", type=str, default=None, help="OpenAI-compatible /v1 base URL.")
    parser.add_argument("--llm-model", type=str, default=None, help="Target model identifier.")
    parser.add_argument("--llm-api-key", type=str, default="", help="Optional Bearer API key.")
    parser.add_argument(
        "--allow-external-egress",
        action="store_true",
        help="Explicit opt-in required by EgressSafeLLMProvider for non-localhost endpoints.",
    )
    parser.add_argument("--timeout-seconds", type=float, default=30.0, help="Per-request HTTP timeout.")
    parser.add_argument(
        "--loopback-smoke",
        action="store_true",
        help="Run full HTTP round-trip against an in-process loopback OpenAI-compatible server.",
    )
    parser.add_argument("--stdout-format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON report.")
    args = parser.parse_args(argv)

    report = run_live_llm_eval(
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        llm_api_key=args.llm_api_key,
        allow_external_egress=args.allow_external_egress,
        timeout_s=args.timeout_seconds,
        loopback_smoke=args.loopback_smoke,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.stdout_format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_markdown(report))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
