"""Static security and UX regression checks for the web frontend."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"
VOICE_INPUT_JS = WEB_DIR / "static" / "js" / "components" / "voice_input.js"
FRONTEND_SUFFIXES = frozenset({".js", ".mjs", ".cjs", ".html", ".htm"})

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("innerHTML", re.compile(r"\binnerHTML\b")),
    ("insertAdjacentHTML", re.compile(r"\binsertAdjacentHTML\b")),
    ("outerHTML", re.compile(r"\bouterHTML\b")),
    ("eval", re.compile(r"\beval\s*\(")),
    ("new Function", re.compile(r"\bnew\s+Function\s*\(")),
    ("document.write", re.compile(r"\bdocument\.write\s*\(")),
)


def _iter_frontend_files() -> list[Path]:
    assert WEB_DIR.is_dir(), f"Expected frontend directory at {WEB_DIR}"
    files = sorted(
        path
        for path in WEB_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in FRONTEND_SUFFIXES
    )
    assert files, f"No frontend files found under {WEB_DIR}"
    return files


def test_no_unsafe_dom_or_eval_sinks_in_web() -> None:
    """Ensure web/ contains zero unsafe HTML injection or dynamic eval sinks."""
    violations: list[str] = []
    for file_path in _iter_frontend_files():
        rel_path = file_path.relative_to(REPO_ROOT).as_posix()
        content = file_path.read_text(encoding="utf-8")
        for line_no, line in enumerate(content.splitlines(), start=1):
            for label, pattern in FORBIDDEN_PATTERNS:
                if pattern.search(line):
                    violations.append(f"{rel_path}:{line_no}: forbidden {label}")

    assert not violations, "Unsafe frontend patterns found:\n" + "\n".join(violations)


def test_voice_input_has_offline_guard_and_privacy_prompt() -> None:
    """Ensure voice_input.js guards offline start() and keeps privacy_prompt."""
    assert VOICE_INPUT_JS.is_file(), f"Missing {VOICE_INPUT_JS}"
    content = VOICE_INPUT_JS.read_text(encoding="utf-8")

    assert "onLine===false" in content, "Missing offline check in voice_input.js"
    assert "privacy_prompt" in content, "Missing privacy_prompt in voice_input.js"

    offline_idx = content.find("onLine===false")
    start_idx = content.find("rec.start()")
    assert start_idx != -1, "Missing rec.start() in voice_input.js"
    assert offline_idx < start_idx, "Offline check must run before rec.start()"
