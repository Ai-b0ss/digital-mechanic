"""Offline verified downloader and verifier for private external customer materials.

Fetches external engine manuals (6 official PDFs), customer mock ZIP, and/or a prebuilt
index snapshot archive from URLs configured via environment variables or CLI flags.

Security & Integrity Invariants:
  - No customer private URLs or credentials are hardcoded in source code.
  - HTTPS is mandatory for non-loopback hosts (HTTP permitted only for loopback or explicit opt-in).
  - Unsafe IP literals (link-local, unspecified, multicast, reserved) are rejected pre-socket.
  - trust_env=False and follow_redirects=False by default (fail-closed against proxy/redirect leaks).
  - Every downloaded artifact is streamed to a temporary file and verified against an expected
    SHA-256 digest before atomic promotion (6 official manual digests are pinned in contracts.models).
  - Archive extraction enforces Zip-Slip traversal protection, symlink rejection, and byte caps.
  - All CLI output is secret-redacted via TelemetrySanitizer.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import ipaddress
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts.models import OFFICIAL_MANUALS, ManualRecord  # noqa: E402
from economics.redaction import TelemetrySanitizer  # noqa: E402

EXTERNAL_MATERIAL_ENV_VARS: tuple[str, ...] = (
    "DM_EXTERNAL_MANIFEST_URL",
    "DM_EXTERNAL_MANUALS_BASE_URL",
    "DM_EXTERNAL_MOCK_ARCHIVE_URL",
    "DM_EXTERNAL_MOCK_ARCHIVE_SHA256",
    "DM_EXTERNAL_INDEX_ARCHIVE_URL",
    "DM_EXTERNAL_INDEX_ARCHIVE_SHA256",
    "DM_EXTERNAL_MATERIALS_TOKEN",
    "DM_EXTERNAL_MATERIALS_AUTH_HEADER",
    "DM_EXTERNAL_MATERIALS_AUTH_VALUE",
    "DM_EXTERNAL_MATERIALS_BASIC_USER",
    "DM_EXTERNAL_MATERIALS_BASIC_PASS",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
DEFAULT_MAX_FILE_BYTES = 256 * 1024 * 1024  # 256 MiB per file
DEFAULT_MAX_EXTRACTED_BYTES = 512 * 1024 * 1024  # 512 MiB per archive


class ExternalMaterialError(RuntimeError):
    """Raised when URL validation, download authentication, SHA-256, or extraction fails."""


def _redact_url_for_report(raw_url: str) -> str:
    """Strip userinfo, query parameters, and fragments before emitting a URL in reports."""
    parsed = urlsplit(raw_url.strip())
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    sanitized = urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    return TelemetrySanitizer.redact_text(sanitized)


def validate_material_url(raw_url: str, *, allow_insecure_http: bool = False) -> str:
    """Validate an external material URL fail-closed against unsafe schemes and IP ranges."""
    cleaned = (raw_url or "").strip()
    if not cleaned or any(ord(ch) < 32 or ch.isspace() for ch in cleaned):
        raise ExternalMaterialError("External material URL must be a non-empty single-line URL.")
    try:
        parsed = urlsplit(cleaned)
        _ = parsed.port
    except ValueError as exc:
        raise ExternalMaterialError("External material URL has an invalid host or port.") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ExternalMaterialError(f"Unsupported URL scheme {scheme!r}; only https (or loopback http) is allowed.")

    host = (parsed.hostname or "").strip().lower().strip("[]")
    if not host:
        raise ExternalMaterialError("External material URL is missing a hostname.")

    is_loopback = host in _LOOPBACK_HOSTS
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if ip.is_loopback:
            is_loopback = True
        elif ip.is_unspecified or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            raise ExternalMaterialError(f"External material URL IP '{host}' is in a disallowed network range.")
    except ValueError:
        pass

    if scheme == "http" and not is_loopback and not allow_insecure_http:
        raise ExternalMaterialError(
            f"Plaintext HTTP is disallowed for non-loopback host '{host}'; use HTTPS."
        )

    return cleaned


def normalize_sha256(raw_sha: str, *, label: str) -> str:
    """Validate and normalize a 64-character lowercase SHA-256 hex digest."""
    cleaned = (raw_sha or "").strip().lower()
    if not _SHA256_RE.match(cleaned):
        raise ExternalMaterialError(f"Expected a valid 64-hex SHA-256 digest for {label}.")
    return cleaned


def build_auth_headers_from_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build private download authentication headers from environment variables only."""
    src = env if env is not None else os.environ
    headers: dict[str, str] = {"Accept": "*/*"}

    custom_name = (src.get("DM_EXTERNAL_MATERIALS_AUTH_HEADER") or "").strip()
    custom_val = (src.get("DM_EXTERNAL_MATERIALS_AUTH_VALUE") or "").strip()
    token = (src.get("DM_EXTERNAL_MATERIALS_TOKEN") or "").strip()
    basic_user = (src.get("DM_EXTERNAL_MATERIALS_BASIC_USER") or "").strip()
    basic_pass = src.get("DM_EXTERNAL_MATERIALS_BASIC_PASS") or src.get("DM_EXTERNAL_MATERIALS_BASIC_PASSWORD") or ""

    if custom_name and custom_val:
        if any(ch in custom_name for ch in "\r\n:") or any(ch in custom_val for ch in "\r\n"):
            raise ExternalMaterialError("Invalid control character in DM_EXTERNAL_MATERIALS_AUTH_HEADER/VALUE.")
        headers[custom_name] = custom_val
    elif token:
        if any(ch in token for ch in "\r\n"):
            raise ExternalMaterialError("Invalid control character in DM_EXTERNAL_MATERIALS_TOKEN.")
        headers["Authorization"] = f"Bearer {token}"
    elif basic_user and basic_pass:
        encoded = base64.b64encode(f"{basic_user}:{basic_pass}".encode()).decode("ascii")
        headers["Authorization"] = f"Basic {encoded}"

    return headers


def compute_file_sha256(path: Path) -> str:
    """Stream-compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified_file(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str,
    headers: Mapping[str, str] | None = None,
    timeout_seconds: float = 60.0,
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
    allow_insecure_http: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Stream-download a file to a temp staging file, verify SHA-256, and promote atomically."""
    validated_url = validate_material_url(url, allow_insecure_http=allow_insecure_http)
    expected = normalize_sha256(expected_sha256, label=dest_path.name)

    if dest_path.is_file():
        existing_sha = compute_file_sha256(dest_path)
        if hmac.compare_digest(existing_sha, expected):
            return {
                "path": str(dest_path),
                "source_url": _redact_url_for_report(validated_url),
                "sha256": existing_sha,
                "bytes": dest_path.stat().st_size,
                "status": "already_verified",
            }

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest_path.name}.",
        suffix=".download.tmp",
        dir=str(dest_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    timeout = httpx.Timeout(
        connect=min(10.0, float(timeout_seconds)),
        read=float(timeout_seconds),
        write=min(10.0, float(timeout_seconds)),
        pool=min(10.0, float(timeout_seconds)),
    )
    req_headers = dict(headers or {})

    total_bytes = 0
    digest = hashlib.sha256()
    try:
        with httpx.Client(
            trust_env=False,
            follow_redirects=False,
            timeout=timeout,
            transport=transport,
        ) as client:
            with client.stream("GET", validated_url, headers=req_headers) as resp:
                if 300 <= resp.status_code < 400:
                    raise ExternalMaterialError(
                        f"Redirects are disabled for verified private downloads (HTTP {resp.status_code})."
                    )
                if resp.status_code != 200:
                    raise ExternalMaterialError(
                        f"Download failed with HTTP {resp.status_code} for {_redact_url_for_report(validated_url)}."
                    )
                with tmp_path.open("wb") as out_fh:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if not chunk:
                            continue
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            raise ExternalMaterialError(
                                f"Download exceeded max_bytes cap ({max_bytes} bytes) for {dest_path.name}."
                            )
                        digest.update(chunk)
                        out_fh.write(chunk)

        actual_sha = digest.hexdigest()
        if not hmac.compare_digest(actual_sha, expected):
            raise ExternalMaterialError(
                f"SHA-256 mismatch for {dest_path.name}: expected {expected[:16]}..., got {actual_sha[:16]}..."
            )
        os.replace(tmp_path, dest_path)
        return {
            "path": str(dest_path),
            "source_url": _redact_url_for_report(validated_url),
            "sha256": actual_sha,
            "bytes": total_bytes,
            "status": "downloaded_verified",
        }
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def safe_extract_zip(
    archive_path: Path,
    target_dir: Path,
    *,
    strip_single_top_dir: bool = True,
    max_extracted_bytes: int = DEFAULT_MAX_EXTRACTED_BYTES,
) -> dict[str, Any]:
    """Safely extract a ZIP archive with Zip-Slip traversal, symlink, and byte-cap protections."""
    if not archive_path.is_file():
        raise ExternalMaterialError(f"Archive not found: {archive_path}")

    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        if not infos:
            raise ExternalMaterialError(f"Archive is empty: {archive_path.name}")

        normalized_entries: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
        top_dirs: set[str] = set()
        for info in infos:
            raw_name = info.filename.replace("\\", "/")
            if not raw_name or raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                raise ExternalMaterialError(f"Unsafe absolute archive path rejected: {info.filename!r}")
            posix = PurePosixPath(raw_name)
            parts = posix.parts
            if any(part in ("..", "") for part in parts):
                raise ExternalMaterialError(f"Path traversal archive entry rejected: {info.filename!r}")

            # Reject symlinks encoded in POSIX external_attr.
            mode = (info.external_attr >> 16) & 0o170000
            if stat.S_ISLNK(mode):
                raise ExternalMaterialError(f"Symlink archive entry rejected: {info.filename!r}")

            top_dirs.add(parts[0])
            normalized_entries.append((info, posix))

        strip_prefix = (
            strip_single_top_dir
            and len(top_dirs) == 1
            and all(len(posix.parts) > 1 or info.is_dir() for info, posix in normalized_entries)
        )

        target_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(prefix=f".{target_dir.name}.extract.", dir=str(target_dir.parent))
        )
        extracted_files = 0
        extracted_bytes = 0
        try:
            resolved_staging = staging_dir.resolve()
            for info, posix in normalized_entries:
                rel_parts = posix.parts[1:] if strip_prefix else posix.parts
                if not rel_parts:
                    continue
                out_path = (staging_dir / Path(*rel_parts)).resolve()
                if not out_path.is_relative_to(resolved_staging):
                    raise ExternalMaterialError(f"Archive entry escapes target directory: {info.filename!r}")
                if info.is_dir():
                    out_path.mkdir(parents=True, exist_ok=True)
                    continue

                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_fh, out_path.open("wb") as dst_fh:
                    while True:
                        chunk = src_fh.read(65536)
                        if not chunk:
                            break
                        extracted_bytes += len(chunk)
                        if extracted_bytes > max_extracted_bytes:
                            raise ExternalMaterialError(
                                f"Archive extraction exceeded max_extracted_bytes ({max_extracted_bytes})."
                            )
                        dst_fh.write(chunk)
                extracted_files += 1

            # Replace target directory cleanly after full verification.
            if target_dir.exists():
                shutil.rmtree(target_dir)
            shutil.move(str(staging_dir), str(target_dir))
            return {
                "target_dir": str(target_dir),
                "extracted_files": extracted_files,
                "extracted_bytes": extracted_bytes,
                "stripped_top_dir": next(iter(top_dirs)) if strip_prefix else None,
            }
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise


def fetch_json_manifest(
    manifest_url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout_seconds: float = 30.0,
    allow_insecure_http: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Fetch and parse a private JSON materials manifest."""
    validated_url = validate_material_url(manifest_url, allow_insecure_http=allow_insecure_http)
    timeout = httpx.Timeout(
        connect=min(10.0, float(timeout_seconds)),
        read=float(timeout_seconds),
        write=min(10.0, float(timeout_seconds)),
        pool=min(10.0, float(timeout_seconds)),
    )
    with httpx.Client(
        trust_env=False,
        follow_redirects=False,
        timeout=timeout,
        transport=transport,
    ) as client:
        resp = client.get(validated_url, headers=dict(headers or {}))
        if 300 <= resp.status_code < 400:
            raise ExternalMaterialError(f"Redirects are disabled for manifest fetch (HTTP {resp.status_code}).")
        if resp.status_code != 200:
            raise ExternalMaterialError(
                f"Manifest fetch failed with HTTP {resp.status_code} for {_redact_url_for_report(validated_url)}."
            )
        try:
            parsed = resp.json()
        except ValueError as exc:
            raise ExternalMaterialError("External materials manifest is not valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise ExternalMaterialError("External materials manifest must be a JSON object.")
        return parsed


def verify_staged_manuals(
    manuals_dir: Path,
    *,
    catalog: tuple[ManualRecord, ...] = OFFICIAL_MANUALS,
) -> dict[str, Any]:
    """Verify staged local OEM manuals match exact official filenames and SHA-256 digests."""
    verified: list[dict[str, Any]] = []
    missing: list[str] = []
    mismatched: list[dict[str, str]] = []

    for rec in catalog:
        path = manuals_dir / rec.filename
        if not path.is_file():
            missing.append(rec.document_id)
            continue
        actual = compute_file_sha256(path)
        if not hmac.compare_digest(actual, rec.sha256):
            mismatched.append(
                {
                    "document_id": rec.document_id,
                    "expected_sha256_prefix": rec.sha256[:16],
                    "actual_sha256_prefix": actual[:16],
                }
            )
            continue
        verified.append(
            {
                "document_id": rec.document_id,
                "bytes": path.stat().st_size,
                "sha256": actual,
            }
        )

    return {
        "ok": not missing and not mismatched,
        "manuals_dir": str(manuals_dir),
        "verified_count": len(verified),
        "expected_count": len(catalog),
        "missing_document_ids": missing,
        "mismatched": mismatched,
    }


def _verify_staged_index(index_dir: Path) -> dict[str, Any]:
    from rag.index_store import IndexIntegrityError, IndexStore

    try:
        store = IndexStore.load(index_dir, verify_integrity=True)
    except (IndexIntegrityError, OSError, TypeError, ValueError) as exc:
        raise ExternalMaterialError(f"Staged index failed integrity verification: {exc}") from exc
    return {
        "ok": True,
        "index_version": store.manifest.index_version,
        "snapshot_id": store.manifest.snapshot_id,
        "total_pages": store.manifest.total_pages,
        "total_chunks": store.manifest.total_chunks,
        "citable_chunks": store.manifest.citable_chunks,
    }


def run_fetch_and_verify(
    *,
    manuals_dir: Path,
    mock_dir: Path,
    index_dir: Path,
    manifest_url: str = "",
    manuals_base_url: str = "",
    mock_archive_url: str = "",
    mock_archive_sha256: str = "",
    index_archive_url: str = "",
    index_archive_sha256: str = "",
    verify_only: bool = False,
    allow_insecure_http: bool = False,
    timeout_seconds: float = 60.0,
    headers: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Fetch configured private external materials, verify SHA-256 digests, and validate extracts."""
    report: dict[str, Any] = {
        "ok": False,
        "verify_only": verify_only,
        "manuals": None,
        "mock_archive": None,
        "index_archive": None,
    }

    if verify_only:
        manuals_res = verify_staged_manuals(manuals_dir) if manuals_dir.exists() else None
        index_res = _verify_staged_index(index_dir) if (index_dir / "CURRENT.json").is_file() else None
        mock_ok = (mock_dir / "data" / "vehicles.json").is_file() and (mock_dir / "mock_ml" / "app.py").is_file()
        report["manuals"] = manuals_res
        report["index_archive"] = index_res
        report["mock_archive"] = {"ok": mock_ok, "mock_dir": str(mock_dir)} if mock_dir.exists() else None
        report["ok"] = bool(
            (manuals_res is None or manuals_res["ok"])
            and (index_res is None or index_res["ok"])
            and (not mock_dir.exists() or mock_ok)
            and any(x is not None for x in (manuals_res, index_res, report["mock_archive"]))
        )
        return report

    manifest_manuals: dict[str, str] = {}
    if manifest_url:
        manifest = fetch_json_manifest(
            manifest_url,
            headers=headers,
            timeout_seconds=timeout_seconds,
            allow_insecure_http=allow_insecure_http,
            transport=transport,
        )
        raw_manuals = manifest.get("manuals")
        if isinstance(raw_manuals, Mapping):
            for doc_id, item in raw_manuals.items():
                if isinstance(item, str) and item.strip():
                    manifest_manuals[str(doc_id)] = item.strip()
                elif isinstance(item, Mapping) and isinstance(item.get("url"), str):
                    manifest_manuals[str(doc_id)] = str(item["url"]).strip()
        if not mock_archive_url and isinstance(manifest.get("mock_archive"), Mapping):
            mock_archive_url = str(manifest["mock_archive"].get("url") or "").strip()
            mock_archive_sha256 = mock_archive_sha256 or str(manifest["mock_archive"].get("sha256") or "").strip()
        if not index_archive_url and isinstance(manifest.get("index_archive"), Mapping):
            index_archive_url = str(manifest["index_archive"].get("url") or "").strip()
            index_archive_sha256 = index_archive_sha256 or str(manifest["index_archive"].get("sha256") or "").strip()

    if not any((manuals_base_url, manifest_manuals, mock_archive_url, index_archive_url)):
        raise ExternalMaterialError(
            "No external material URLs configured. Set DM_EXTERNAL_MANIFEST_URL, "
            "DM_EXTERNAL_MANUALS_BASE_URL, DM_EXTERNAL_MOCK_ARCHIVE_URL, or DM_EXTERNAL_INDEX_ARCHIVE_URL "
            "(or pass --verify-only)."
        )

    if manuals_base_url or manifest_manuals:
        base_clean = manuals_base_url.rstrip("/")
        if base_clean:
            validate_material_url(base_clean, allow_insecure_http=allow_insecure_http)
        downloaded_manuals: list[dict[str, Any]] = []
        for rec in OFFICIAL_MANUALS:
            target_url = manifest_manuals.get(rec.document_id)
            if not target_url and base_clean:
                target_url = f"{base_clean}/{quote(rec.filename)}"
            if not target_url:
                raise ExternalMaterialError(
                    f"Missing download URL for official manual {rec.document_id} ({rec.filename})."
                )
            item_res = download_verified_file(
                target_url,
                manuals_dir / rec.filename,
                expected_sha256=rec.sha256,
                headers=headers,
                timeout_seconds=timeout_seconds,
                allow_insecure_http=allow_insecure_http,
                transport=transport,
            )
            downloaded_manuals.append({"document_id": rec.document_id, **item_res})
        verify_res = verify_staged_manuals(manuals_dir)
        if not verify_res["ok"]:
            raise ExternalMaterialError(f"Manual verification failed after download: {verify_res}")
        report["manuals"] = {"ok": True, "count": len(downloaded_manuals), "items": downloaded_manuals}

    if mock_archive_url:
        if not mock_archive_sha256:
            raise ExternalMaterialError("DM_EXTERNAL_MOCK_ARCHIVE_SHA256 is required for verified mock download.")
        with tempfile.TemporaryDirectory(prefix="dm_fetch_mock_") as tmp_dl:
            zip_dest = Path(tmp_dl) / "customer_mock.zip"
            dl_info = download_verified_file(
                mock_archive_url,
                zip_dest,
                expected_sha256=mock_archive_sha256,
                headers=headers,
                timeout_seconds=timeout_seconds,
                allow_insecure_http=allow_insecure_http,
                transport=transport,
            )
            extract_info = safe_extract_zip(zip_dest, mock_dir, strip_single_top_dir=True)
        report["mock_archive"] = {"ok": True, "download": dl_info, "extract": extract_info}

    if index_archive_url:
        if not index_archive_sha256:
            raise ExternalMaterialError("DM_EXTERNAL_INDEX_ARCHIVE_SHA256 is required for verified index download.")
        with tempfile.TemporaryDirectory(prefix="dm_fetch_index_") as tmp_dl:
            zip_dest = Path(tmp_dl) / "index_snapshot.zip"
            dl_info = download_verified_file(
                index_archive_url,
                zip_dest,
                expected_sha256=index_archive_sha256,
                headers=headers,
                timeout_seconds=timeout_seconds,
                allow_insecure_http=allow_insecure_http,
                transport=transport,
            )
            extract_info = safe_extract_zip(zip_dest, index_dir, strip_single_top_dir=True)
        index_verify = _verify_staged_index(index_dir)
        report["index_archive"] = {
            "ok": True,
            "download": dl_info,
            "extract": extract_info,
            "integrity": index_verify,
        }

    report["ok"] = True
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify private external customer materials from URL env variables."
    )
    parser.add_argument(
        "--manifest-url",
        default=os.getenv("DM_EXTERNAL_MANIFEST_URL", ""),
        help="Optional private JSON manifest URL (defaults to DM_EXTERNAL_MANIFEST_URL).",
    )
    parser.add_argument(
        "--manuals-base-url",
        default=os.getenv("DM_EXTERNAL_MANUALS_BASE_URL", ""),
        help="Private base URL for the 6 official OEM PDFs (defaults to DM_EXTERNAL_MANUALS_BASE_URL).",
    )
    parser.add_argument(
        "--mock-archive-url",
        default=os.getenv("DM_EXTERNAL_MOCK_ARCHIVE_URL", ""),
        help="Private URL for the customer mock ZIP archive (defaults to DM_EXTERNAL_MOCK_ARCHIVE_URL).",
    )
    parser.add_argument(
        "--mock-archive-sha256",
        default=os.getenv("DM_EXTERNAL_MOCK_ARCHIVE_SHA256", ""),
        help="Expected SHA-256 digest of the customer mock ZIP (defaults to DM_EXTERNAL_MOCK_ARCHIVE_SHA256).",
    )
    parser.add_argument(
        "--index-archive-url",
        default=os.getenv("DM_EXTERNAL_INDEX_ARCHIVE_URL", ""),
        help="Private URL for a prebuilt verified index snapshot ZIP (defaults to DM_EXTERNAL_INDEX_ARCHIVE_URL).",
    )
    parser.add_argument(
        "--index-archive-sha256",
        default=os.getenv("DM_EXTERNAL_INDEX_ARCHIVE_SHA256", ""),
        help="Expected SHA-256 digest of the index archive (defaults to DM_EXTERNAL_INDEX_ARCHIVE_SHA256).",
    )
    parser.add_argument(
        "--manuals-dir",
        type=Path,
        default=Path(os.getenv("DM_MANUALS_DIR", "") or "data/manuals"),
        help="Target directory for verified OEM PDFs outside Git (default: data/manuals).",
    )
    parser.add_argument(
        "--mock-dir",
        type=Path,
        default=Path("data/mock"),
        help="Target directory for extracted customer mocks outside Git (default: data/mock).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path(os.getenv("DM_INDEX_DIR", "") or "data/index"),
        help="Target directory for verified index snapshot outside Git (default: data/index).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify already-staged local manuals, mock files, and index integrity without network calls.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds (default: 60.0).",
    )
    parser.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="Allow non-loopback plaintext HTTP URLs (testing only; disabled by default).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        headers = build_auth_headers_from_env()
        result = run_fetch_and_verify(
            manuals_dir=args.manuals_dir,
            mock_dir=args.mock_dir,
            index_dir=args.index_dir,
            manifest_url=args.manifest_url.strip(),
            manuals_base_url=args.manuals_base_url.strip(),
            mock_archive_url=args.mock_archive_url.strip(),
            mock_archive_sha256=args.mock_archive_sha256.strip(),
            index_archive_url=args.index_archive_url.strip(),
            index_archive_sha256=args.index_archive_sha256.strip(),
            verify_only=args.verify_only,
            allow_insecure_http=args.allow_insecure_http,
            timeout_seconds=args.timeout,
            headers=headers,
        )
    except (ExternalMaterialError, httpx.HTTPError, OSError, zipfile.BadZipFile) as exc:
        safe_msg = TelemetrySanitizer.redact_text(str(exc))
        print(json.dumps({"ok": False, "error": safe_msg}, ensure_ascii=False), file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
