"""Run Playwright against the same isolated fixture stack as the HTTP smoke."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import httpx

from scripts.smoke import _run_local_loopback_stack, _select_smoke_candidates


def main() -> int:
    test_dir = Path(__file__).resolve().parents[1] / "tests" / "browser"
    with _run_local_loopback_stack() as base_url:
        with httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client:
            c1, c3, _ = _select_smoke_candidates(client)
        env = {
            **os.environ,
            "DM_BROWSER_BASE_URL": base_url,
            "DM_BROWSER_C1": json.dumps(c1),
            "DM_BROWSER_C3": json.dumps(c3),
        }
        return subprocess.run(["npm", "test"], cwd=test_dir, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
