"""License, dependency, OEM manual SHA-256, and Git history hygiene gate."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts.models import OFFICIAL_MANUALS  # noqa: E402

MAX_ALLOWED_PDF_BYTES = 100 * 1024  # 100 KB

PERMITTED_PACKAGES: frozenset[str] = frozenset({"snowballstemmer"})

BANNED_PACKAGE_WILDCARD_PREFIXES: tuple[str, ...] = (
    "pymupdf",
    "rapidocr",
    "reportlab",
)

BANNED_PACKAGE_EXACT_PREFIXES: tuple[str, ...] = ("fitz",)

BANNED_PACKAGE_PREFIXES: tuple[str, ...] = (
    *BANNED_PACKAGE_WILDCARD_PREFIXES,
    *BANNED_PACKAGE_EXACT_PREFIXES,
)

BANNED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "fitz",
        "pymupdf",
        "reportlab",
        "rapidocr",
        "rapidocr_onnxruntime",
    }
)

OFFICIAL_OEM_SHA256S: dict[str, str] = {m.sha256: m.document_id for m in OFFICIAL_MANUALS}
OFFICIAL_OEM_FILENAMES: frozenset[str] = frozenset(m.filename.lower() for m in OFFICIAL_MANUALS)

# Official customer mock archive and files must remain external outside public Git history.
OFFICIAL_CUSTOMER_MOCK_SHA256S: dict[str, str] = {
    "a76b22573a0b7185229827fe148d94c35a93a2b4ec8bc47daedbb3f100490e1e": "neurodvs_hackathon_mock_2026-11-16.zip",
    "7011e79870b97cba26c08ea8323ba90a316b17bcde185693e59a2582db359ac8": "official_mock/data/vehicles.json",
    "021bf7ffc72a659774bc23b43b21a5e26d47f9326fcd6bd2899e31589bb5fe35": "official_mock/data/fault_types.json",
    "46db07d683b49afe6dcec3491daac384b7ba932c96a3a7b76c09e6396f340b3e": "official_mock/mock_ml/app.py",
    "b457e4d85fb9672128c134785ff8afd0ed93e66e0191cec82043bac8149dfca8": "official_mock/mock_toir/app.py",
    "08fb1671bbd15e058ce131220db05b39b2beac00b9990e07fba1410a58ed0274": "official_mock/openapi_ml.json",
    "abd09f84013bc0929ea8d623a09e09e50c948b32c7db1d70aaa121b2bce4adf4": "official_mock/openapi_toir.json",
}

_CUSTOMER_MOCK_PATH_RE = re.compile(
    r"(^|/)(?:data/mock|data/manuals|data/state|data/backups|mock_ml|mock_toir)(/|$)"
    r"|neurodvs_hackathon_mock"
    r"|(^|/)(?:openapi_ml|openapi_toir)\.json$",
    re.IGNORECASE,
)
_FORBIDDEN_DOC_ARCHIVE_SUFFIXES: tuple[str, ...] = (".zip", ".docx", ".xlsx")
_COPYLEFT_LICENSE_RE = re.compile(r"\b(?:agpl|gpl(?:v[123])?|copyleft)\b", re.IGNORECASE)

_IGNORED_WORKTREE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
    }
)

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_DERIVED_INDEX_RE = re.compile(r"(ya?mz|zmz).*index.*\.jsonl?$", re.IGNORECASE)
_OEM_PDF_PATH_HINT_RE = re.compile(
    r"(^|/)(manuals?|customer|reference_pdfs?|oem|inputs/pdf)(/|$)|(ya?mz|zmz|ямз|змз)",
    re.IGNORECASE,
)
_REQ_FILE_RE = re.compile(r"^requirements[\w.-]*\.(in|txt)$", re.IGNORECASE)
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PRIVATE_KEY", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b")),
    ("GITHUB_PAT", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("YANDEX_OAUTH", re.compile(r"\by0_[A-Za-z0-9_\-]{20,}\b")),
    ("CUSTOMER_YANDEX_DISK_URL", re.compile(r"https?://disk\.yandex\.ru/d/[A-Za-z0-9_-]+", re.IGNORECASE)),
)


@dataclass(frozen=True)
class GateFinding:
    """Single policy violation detected by the gate."""

    rule: str
    source: str
    path: str
    detail: str


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def is_banned_package(raw_name: str) -> bool:
    """Return True if a normalized package name is banned (snowballstemmer is permitted)."""
    norm = _normalize_pkg_name(raw_name)
    if norm in PERMITTED_PACKAGES:
        return False
    if any(norm.startswith(prefix) for prefix in BANNED_PACKAGE_WILDCARD_PREFIXES):
        return True
    return any(
        norm == prefix or norm.startswith(f"{prefix}-")
        for prefix in BANNED_PACKAGE_EXACT_PREFIXES
    )


def _extract_req_name(spec: str) -> str | None:
    stripped = spec.split("#", 1)[0].strip()
    if not stripped or stripped.startswith(("-", "--")):
        return None
    match = _REQ_NAME_RE.match(stripped)
    return match.group(1) if match else None


def _check_requirements_bytes(rel_path: str, data: bytes, source: str) -> list[GateFinding]:
    findings: list[GateFinding] = []
    text = data.decode("utf-8", errors="replace")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        pkg_name = _extract_req_name(raw_line)
        if pkg_name and is_banned_package(pkg_name):
            findings.append(
                GateFinding(
                    rule="BANNED_DEPENDENCY",
                    source=source,
                    path=rel_path,
                    detail=f"Banned package {pkg_name!r} at line {line_no}",
                )
            )
    return findings


def _check_pyproject_bytes(rel_path: str, data: bytes, source: str) -> list[GateFinding]:
    findings: list[GateFinding] = []
    try:
        parsed = tomllib.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        return findings

    specs: list[str] = []
    project = parsed.get("project")
    if isinstance(project, dict):
        deps = project.get("dependencies")
        if isinstance(deps, list):
            specs.extend(item for item in deps if isinstance(item, str))
        opt_deps = project.get("optional-dependencies")
        if isinstance(opt_deps, dict):
            for group_deps in opt_deps.values():
                if isinstance(group_deps, list):
                    specs.extend(item for item in group_deps if isinstance(item, str))

    dep_groups = parsed.get("dependency-groups")
    if isinstance(dep_groups, dict):
        for group_deps in dep_groups.values():
            if isinstance(group_deps, list):
                specs.extend(item for item in group_deps if isinstance(item, str))

    tool = parsed.get("tool")
    if isinstance(tool, dict):
        poetry = tool.get("poetry")
        if isinstance(poetry, dict):
            poetry_deps = poetry.get("dependencies")
            if isinstance(poetry_deps, dict):
                specs.extend(key for key in poetry_deps if isinstance(key, str))

    for spec in specs:
        pkg_name = _extract_req_name(spec)
        if pkg_name and is_banned_package(pkg_name):
            findings.append(
                GateFinding(
                    rule="BANNED_DEPENDENCY",
                    source=source,
                    path=rel_path,
                    detail=f"Banned package {pkg_name!r} in pyproject.toml",
                )
            )
    return findings


def _is_banned_import_root(root: str) -> bool:
    lowered = root.lower()
    return lowered in BANNED_IMPORT_ROOTS or is_banned_package(lowered)


def _check_python_imports(rel_path: str, data: bytes, source: str) -> list[GateFinding]:
    findings: list[GateFinding] = []
    try:
        tree = ast.parse(data.decode("utf-8"))
    except (UnicodeDecodeError, SyntaxError):
        return findings

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0].lower()
                if _is_banned_import_root(root):
                    findings.append(
                        GateFinding(
                            rule="BANNED_IMPORT",
                            source=source,
                            path=rel_path,
                            detail=f"Banned import {alias.name!r} at line {node.lineno}",
                        )
                    )
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0].lower()
            if _is_banned_import_root(root):
                findings.append(
                    GateFinding(
                        rule="BANNED_IMPORT",
                        source=source,
                        path=rel_path,
                        detail=f"Banned import from {node.module!r} at line {node.lineno}",
                    )
                )
    return findings


def check_blob(
    rel_path: str,
    data: bytes,
    *,
    source: str,
    banned_sha256s: Mapping[str, str] = OFFICIAL_OEM_SHA256S,
    banned_filenames: frozenset[str] = OFFICIAL_OEM_FILENAMES,
    banned_mock_sha256s: Mapping[str, str] = OFFICIAL_CUSTOMER_MOCK_SHA256S,
) -> list[GateFinding]:
    """Inspect a single file or Git blob against all license, OEM, mock-pack, and hygiene rules."""
    findings: list[GateFinding] = []
    posix_path = rel_path.replace("\\", "/")
    while posix_path.startswith("./"):
        posix_path = posix_path[2:]
    path_lower = posix_path.lower()
    name = PurePosixPath(posix_path).name
    name_lower = name.lower()

    digest = hashlib.sha256(data).hexdigest()
    if digest in banned_sha256s:
        findings.append(
            GateFinding(
                rule="OEM_PDF_SHA256",
                source=source,
                path=posix_path,
                detail=f"Blob SHA-256 matches protected manual {banned_sha256s[digest]} ({digest})",
            )
        )

    if digest in banned_mock_sha256s:
        findings.append(
            GateFinding(
                rule="CUSTOMER_MOCK_SHA256",
                source=source,
                path=posix_path,
                detail=f"Blob SHA-256 matches external customer mock artifact {banned_mock_sha256s[digest]} ({digest})",
            )
        )

    if _CUSTOMER_MOCK_PATH_RE.search(posix_path):
        findings.append(
            GateFinding(
                rule="CUSTOMER_MOCK_OR_DATA_PATH",
                source=source,
                path=posix_path,
                detail="External customer mock/manual/runtime data path is forbidden in repository",
            )
        )

    if name_lower.endswith(_FORBIDDEN_DOC_ARCHIVE_SUFFIXES):
        findings.append(
            GateFinding(
                rule="FORBIDDEN_ARCHIVE_OR_OFFICE_DOC",
                source=source,
                path=posix_path,
                detail=f"Archive or office document ({PurePosixPath(name_lower).suffix}) is forbidden in repository",
            )
        )

    if name_lower == "package-lock.json":
        try:
            parsed_lock = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed_lock = None
        if isinstance(parsed_lock, dict) and isinstance(parsed_lock.get("packages"), dict):
            for pkg_key, pkg_meta in parsed_lock["packages"].items():
                if not pkg_key or not isinstance(pkg_meta, dict):
                    continue
                lic = str(pkg_meta.get("license") or "")
                if lic and _COPYLEFT_LICENSE_RE.search(lic):
                    findings.append(
                        GateFinding(
                            rule="COPYLEFT_NODE_DEPENDENCY",
                            source=source,
                            path=posix_path,
                            detail=f"Copyleft license {lic!r} on Node dependency {pkg_key!r}",
                        )
                    )

    if name_lower in banned_filenames:
        findings.append(
            GateFinding(
                rule="OEM_FILENAME",
                source=source,
                path=posix_path,
                detail=f"Protected manual filename detected: {name}",
            )
        )

    if name_lower.endswith(".pdf"):
        if len(data) > MAX_ALLOWED_PDF_BYTES:
            findings.append(
                GateFinding(
                    rule="OVERSIZED_PDF",
                    source=source,
                    path=posix_path,
                    detail=f"PDF exceeds {MAX_ALLOWED_PDF_BYTES} bytes ({len(data)} bytes)",
                )
            )
        elif _OEM_PDF_PATH_HINT_RE.search(posix_path):
            findings.append(
                GateFinding(
                    rule="OEM_PDF_PATH",
                    source=source,
                    path=posix_path,
                    detail="PDF located under restricted manual or engine path",
                )
            )

    if (
        _DERIVED_INDEX_RE.search(name_lower)
        or path_lower.startswith("data/index/")
        or "/data/index/" in path_lower
    ):
        findings.append(
            GateFinding(
                rule="DERIVED_OEM_INDEX",
                source=source,
                path=posix_path,
                detail="Derived manual index artifact is forbidden in repository",
            )
        )

    if name_lower.endswith(".webp"):
        findings.append(
            GateFinding(
                rule="BANNED_WEBP_ASSET",
                source=source,
                path=posix_path,
                detail="WebP rendered manual asset is forbidden in repository",
            )
        )

    if name_lower == "chunks.jsonl":
        text_lower = data.decode("utf-8", errors="replace").lower()
        for sha, doc_id in banned_sha256s.items():
            if sha in text_lower:
                findings.append(
                    GateFinding(
                        rule="OEM_CHUNKS_CONTENT",
                        source=source,
                        path=posix_path,
                        detail=f"chunks.jsonl references protected manual hash {doc_id}",
                    )
                )
        for fname in banned_filenames:
            if fname in text_lower:
                findings.append(
                    GateFinding(
                        rule="OEM_CHUNKS_CONTENT",
                        source=source,
                        path=posix_path,
                        detail=f"chunks.jsonl references protected manual filename {fname}",
                    )
                )

    if name_lower == ".env" or (name_lower.startswith(".env.") and name_lower != ".env.example"):
        findings.append(
            GateFinding(
                rule="COMMITTED_ENV_FILE",
                source=source,
                path=posix_path,
                detail="Local .env file must not be stored in repository",
            )
        )

    if name_lower.endswith((".pem", ".key", ".p12", ".pfx", ".sqlite", ".sqlite3", ".db")):
        findings.append(
            GateFinding(
                rule="FORBIDDEN_SECRET_OR_DB",
                source=source,
                path=posix_path,
                detail="Private key or database file is forbidden in repository",
            )
        )

    if _REQ_FILE_RE.match(name_lower):
        findings.extend(_check_requirements_bytes(posix_path, data, source))
    elif name_lower == "pyproject.toml":
        findings.extend(_check_pyproject_bytes(posix_path, data, source))

    if name_lower.endswith(".py") and path_lower != "scripts/license_gate.py":
        findings.extend(_check_python_imports(posix_path, data, source))

    if (
        len(data) <= 2 * 1024 * 1024
        and b"\x00" not in data[:4096]
        and not path_lower.startswith("tests/")
        and path_lower != "scripts/license_gate.py"
    ):
        text = data.decode("utf-8", errors="ignore")
        for label, pattern in _SECRET_PATTERNS:
            if pattern.search(text):
                findings.append(
                    GateFinding(
                        rule="POTENTIAL_SECRET",
                        source=source,
                        path=posix_path,
                        detail=f"Detected secret pattern {label}",
                    )
                )

    return findings


def check_working_tree(
    repo_root: Path,
    *,
    banned_sha256s: Mapping[str, str] = OFFICIAL_OEM_SHA256S,
    banned_filenames: frozenset[str] = OFFICIAL_OEM_FILENAMES,
) -> list[GateFinding]:
    """Scan all files in the repository working tree."""
    findings: list[GateFinding] = []
    root = repo_root.resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in _IGNORED_WORKTREE_DIRS or part.startswith(".venv-") for part in rel_parts):
            continue
        rel_posix = "/".join(rel_parts)
        data = path.read_bytes()
        findings.extend(
            check_blob(
                rel_posix,
                data,
                source="working_tree",
                banned_sha256s=banned_sha256s,
                banned_filenames=banned_filenames,
            )
        )
    return findings


def _run_git(repo_root: Path, args: list[str], *, input_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "-c", "core.quotepath=false", *args],
        input=input_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (exit {proc.returncode}): {stderr}")
    return proc.stdout


def _read_git_blobs(repo_root: Path, oids: list[str]) -> dict[str, bytes]:
    if not oids:
        return {}
    batch_input = ("\n".join(oids) + "\n").encode("utf-8")
    raw = _run_git(repo_root, ["cat-file", "--batch"], input_bytes=batch_input)
    stream = io.BytesIO(raw)
    blobs: dict[str, bytes] = {}
    for expected_oid in oids:
        header = stream.readline()
        if not header:
            raise RuntimeError(f"Unexpected EOF reading git blob {expected_oid}")
        parts = header.decode("utf-8", errors="replace").strip().split()
        if len(parts) < 3 or parts[1] != "blob":
            raise RuntimeError(f"Unexpected git cat-file header: {header!r}")
        oid = parts[0]
        size = int(parts[2])
        content = stream.read(size)
        stream.read(1)  # trailing LF emitted by git cat-file --batch
        blobs[oid] = content
    return blobs


def check_git_history(
    repo_root: Path,
    *,
    banned_sha256s: Mapping[str, str] = OFFICIAL_OEM_SHA256S,
    banned_filenames: frozenset[str] = OFFICIAL_OEM_FILENAMES,
) -> list[GateFinding]:
    """Scan every reachable blob across full Git history for OEM assets, banned deps, and secrets."""
    root = repo_root.resolve()
    rev_list = _run_git(root, ["rev-list", "--all", "--objects"])
    if not rev_list.strip():
        return []

    meta_out = _run_git(
        root,
        ["cat-file", "--batch-check=%(objecttype)\t%(objectname)\t%(objectsize)\t%(rest)"],
        input_bytes=rev_list,
    )

    blob_entries: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    unique_oids: list[str] = []
    seen_oids: set[str] = set()

    for line in meta_out.decode("utf-8", errors="replace").splitlines():
        parts = line.split("\t", 3)
        if len(parts) < 4 or parts[0] != "blob":
            continue
        oid = parts[1]
        rel_path = parts[3]
        if not rel_path:
            continue
        pair = (oid, rel_path)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            blob_entries.append(pair)
        if oid not in seen_oids:
            seen_oids.add(oid)
            unique_oids.append(oid)

    blobs = _read_git_blobs(root, unique_oids)
    findings: list[GateFinding] = []
    for oid, rel_path in blob_entries:
        findings.extend(
            check_blob(
                rel_path,
                blobs[oid],
                source=f"git_history:{oid[:12]}",
                banned_sha256s=banned_sha256s,
                banned_filenames=banned_filenames,
            )
        )
    return findings


def run_gate(
    repo_root: Path,
    *,
    check_git_history_flag: bool = False,
    banned_sha256s: Mapping[str, str] = OFFICIAL_OEM_SHA256S,
    banned_filenames: frozenset[str] = OFFICIAL_OEM_FILENAMES,
) -> list[GateFinding]:
    """Run working-tree and optional full Git-history verification."""
    findings = check_working_tree(
        repo_root,
        banned_sha256s=banned_sha256s,
        banned_filenames=banned_filenames,
    )
    if check_git_history_flag:
        findings.extend(
            check_git_history(
                repo_root,
                banned_sha256s=banned_sha256s,
                banned_filenames=banned_filenames,
            )
        )
    return findings


def build_gate_report(
    repo_root: Path,
    *,
    check_git_history_flag: bool = False,
) -> dict[str, Any]:
    """Run gate checks and return a structured machine-readable audit report."""
    root = repo_root.resolve()
    findings = run_gate(root, check_git_history_flag=check_git_history_flag)
    history_commits: int | None = None
    if check_git_history_flag:
        rev_count = _run_git(root, ["rev-list", "--all", "--count"]).decode("utf-8", errors="replace").strip()
        history_commits = int(rev_count) if rev_count.isdigit() else None
    return {
        "passed": not findings,
        "repo_root": str(root),
        "check_git_history": check_git_history_flag,
        "git_commits_scanned": history_commits,
        "protected_manual_hashes_checked": len(OFFICIAL_OEM_SHA256S),
        "protected_customer_mock_hashes_checked": len(OFFICIAL_CUSTOMER_MOCK_SHA256S),
        "findings_count": len(findings),
        "findings": [
            {"rule": f.rule, "source": f.source, "path": f.path, "detail": f.detail}
            for f in findings
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify dependency licenses, OEM manual & mock exclusions, and Git history hygiene."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root directory to scan.",
    )
    parser.add_argument(
        "--check-git-history",
        action="store_true",
        help="Also inspect all reachable Git blobs across full repository history.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON audit output.",
    )
    args = parser.parse_args(argv)

    try:
        report = build_gate_report(args.repo_root, check_git_history_flag=args.check_git_history)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["passed"] else 1

    if not report["passed"]:
        for finding in report["findings"]:
            print(
                f"FAIL [{finding['rule']}] ({finding['source']}) {finding['path']}: {finding['detail']}",
                file=sys.stderr,
            )
        print(f"License gate failed with {report['findings_count']} finding(s).", file=sys.stderr)
        return 1

    scope = "working tree + full Git history" if args.check_git_history else "working tree"
    print(
        f"OK: license_gate passed ({scope}, {report['protected_manual_hashes_checked']} protected manual hashes "
        f"and {report['protected_customer_mock_hashes_checked']} customer mock hashes checked)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
