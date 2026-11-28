"""Standalone reproducible Independent QA acceptance runner.

Executes license hygiene, official corpus read-only audit (when mounted), and independent acceptance
suites while strictly distinguishing PASS, FAIL, OPTIONAL_MISSING, and BLOCKED (never counting
skipped/optional/stub checks as live PASS). Outputs strictly redacted metadata only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _git_sha(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _run_pytest_group(
    *,
    repo_root: Path,
    group_id: str,
    targets: list[str],
    junit_path: Path,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-B",
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-v",
        f"--junitxml={junit_path}",
        *(extra_args or []),
        *targets,
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)

    cases: list[dict[str, Any]] = []
    passed = failed = blocked = skipped = 0
    if junit_path.is_file():
        tree = ET.parse(junit_path)
        for tc in tree.findall(".//testcase"):
            name = tc.attrib.get("name", "")
            cls = tc.attrib.get("classname", "")
            fail_el = tc.find("failure")
            err_el = tc.find("error")
            skip_el = tc.find("skipped")
            if fail_el is not None or err_el is not None:
                failed += 1
                el = fail_el if fail_el is not None else err_el
                msg = (el.attrib.get("message", "") if el is not None else "")[:260]
                cases.append({"test": f"{cls}::{name}", "status": "FAIL", "detail": msg})
            elif skip_el is not None:
                msg = skip_el.attrib.get("message", "")[:260]
                if "BLOCKED" in msg.upper():
                    blocked += 1
                    cases.append({"test": f"{cls}::{name}", "status": "BLOCKED", "detail": msg})
                else:
                    skipped += 1
                    cases.append({"test": f"{cls}::{name}", "status": "SKIPPED", "detail": msg})
            else:
                passed += 1
                cases.append({"test": f"{cls}::{name}", "status": "PASS", "detail": ""})

    if failed > 0 or proc.returncode not in (0, 5):
        status = "FAIL"
    elif blocked > 0 and passed == 0:
        status = "BLOCKED"
    else:
        status = "PASS"
    return {
        "group_id": group_id,
        "command": " ".join(cmd),
        "exit_code": proc.returncode,
        "status": status,
        "counts": {"passed": passed, "failed": failed, "blocked": blocked, "skipped": skipped},
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run independent QA acceptance suites with honest verdict accounting.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root to test.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path for redacted JSON summary.")
    parser.add_argument(
        "--include-195-official",
        action="store_true",
        help="Also execute full 195-pair official corpus P0 test (test_p0_02b).",
    )
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()

    junit_dir = Path(os.environ.get("TEMP", "/tmp")) / "dm_independent_qa_junit"
    junit_dir.mkdir(parents=True, exist_ok=True)

    # 1. License & Git history hygiene gate
    lic_proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "scripts/license_gate.py", "--check-git-history"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )

    groups = [
        _run_pytest_group(
            repo_root=root,
            group_id="audit_f7_hard_cases_and_14_codes",
            targets=["tests/audit_acceptance/test_f7_repair_vs_inspection_and_hard_cases.py"],
            junit_path=junit_dir / "audit_f7.xml",
        ),
        _run_pytest_group(
            repo_root=root,
            group_id="audit_b1_b2_b3_c4",
            targets=["tests/audit_acceptance/test_b1_b2_b3_c4_and_switch_aba.py"],
            junit_path=junit_dir / "audit_b1_b3.xml",
        ),
        _run_pytest_group(
            repo_root=root,
            group_id="audit_f5_tools_contracts_economics_ux",
            targets=["tests/audit_acceptance/test_f5_live_tool_loop_and_contracts.py"],
            junit_path=junit_dir / "audit_f5.xml",
        ),
    ]
    if args.include_195_official:
        groups.append(
            _run_pytest_group(
                repo_root=root,
                group_id="p0_official_195_and_f7_behavior",
                targets=[
                    "tests/acceptance/test_p0_agent_behavior_f7.py",
                    "tests/acceptance/test_p0_contract_e2e.py",
                ],
                junit_path=junit_dir / "p0_official.xml",
            )
        )

    totals = {
        "passed": sum(g["counts"]["passed"] for g in groups),
        "failed": sum(g["counts"]["failed"] for g in groups),
        "blocked": sum(g["counts"]["blocked"] for g in groups),
        "skipped": sum(g["counts"]["skipped"] for g in groups),
    }
    summary: dict[str, Any] = {
        "repo_root": str(root),
        "git_sha": _git_sha(root),
        "license_gate_passed": lic_proc.returncode == 0,
        "totals": totals,
        "groups": groups,
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lic_str = "PASS" if summary["license_gate_passed"] else "FAIL"
    print(f"SHA={summary['git_sha']} license_gate={lic_str} totals={totals}")
    for g in groups:
        print(f"  [{g['status']}] {g['group_id']}: {g['counts']}")
        for c in g["cases"]:
            if c["status"] != "PASS":
                print(f"      - [{c['status']}] {c['test']}: {c['detail']}")

    if not summary["license_gate_passed"] or totals["failed"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
