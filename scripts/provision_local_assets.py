#!/usr/bin/env python3
"""Provision and verify local non-redistributable TGK UI stand assets (8 engine JPGs + Furore font).

Usage:
    python scripts/provision_local_assets.py --verify-only
    python scripts/provision_local_assets.py --source <dir_containing_assets>
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = REPO_ROOT / "web" / "static"

# (relative target under web/static, accepted source filenames, expected SHA-256 uppercase)
LOCAL_ASSET_MANIFEST: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "engines/yamz-536.jpg",
        ("yamz-536.jpg",),
        "54254F21B5F99239FF926DAA0C7656520C90137FBE88C4FFA9637602C33FE793",
    ),
    (
        "engines/yamz-536-right.jpg",
        ("yamz-536-right.jpg",),
        "1C43B77C619C7376970B4219EC21AACBDBFC47A46ABDAD50BB9AB6151A07E3F4",
    ),
    (
        "engines/yamz-536-clutch.jpg",
        ("yamz-536-clutch.jpg",),
        "53AD94DD72AFA1F9AAAEFE5FF9BB42B20CE29E939C51F278F83F68AE7AC7802D",
    ),
    (
        "engines/yamz-236m2.jpg",
        ("yamz-236m2.jpg",),
        "14F9D701405B5871D21A82813B42A26849AB787DF1020F66157F35243DDD33B0",
    ),
    (
        "engines/yamz-236m2-clutch.jpg",
        ("yamz-236m2-clutch.jpg",),
        "4889E24E774EF05FEC8FB9F4707486E38A90B51A61B65796F65A166241E50677",
    ),
    (
        "engines/zmz-5234.jpg",
        ("zmz-5234.jpg",),
        "B7E71E7EA5C214EA37F61C60241139D8CDF70FA48E02CF8731775992F51EF3AE",
    ),
    (
        "engines/zmz-5234-clutch.jpg",
        ("zmz-5234-clutch.jpg",),
        "CF5DFDE478CC60263D2B7C24379A4D21B5C4C1E760DD57260F54B641CFDBB9C9",
    ),
    (
        "engines/zmz-409.jpg",
        ("zmz-409.jpg",),
        "0B6DDB315E45D71594D8BA67B5D48DEDDCE207160FCD9D5484858D84AFF5D34E",
    ),
    (
        "fonts/furore-400-all.woff",
        ("furore-400-all.woff", "Furore.woff"),
        "2ED6CC7A42897842A861F9337C83F7DF6E2D1DDF28F70A878E374CB29FFEBCD3",
    ),
)

REDISTRIBUTABLE_FONTS: tuple[tuple[str, str], ...] = (
    ("fonts/inter-var-cyr.woff2", "71D5EE93CC1E9F1D520A3A8B66456DE18C7879D8DF09D57FCD2EAFF75FEF0075"),
    ("fonts/inter-var-lat.woff2", "3100E775E8616CD2611BEECFA23A4263D7037586789B43F035236A2E6FBD4C62"),
    ("fonts/ibm-plex-mono-400-lat.woff2", "7CED53420784C93CECCCB7C27237594F0E41E5A7990581565F0AEF8EDA9E9D2F"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def find_source_file(source_root: Path, rel_target: str, names: tuple[str, ...]) -> Path | None:
    candidates = [
        source_root / rel_target,
        source_root / "web" / "static" / rel_target,
        source_root / "prototype" / "web" / "assets" / rel_target,
        source_root / "assets" / rel_target,
    ]
    for name in names:
        candidates.extend(
            [
                source_root / name,
                source_root / "engines" / name,
                source_root / "fonts" / name,
                source_root / "prototype" / "web" / "assets" / "engines" / name,
                source_root / "prototype" / "web" / "assets" / "fonts" / name,
            ]
        )
    for c in candidates:
        if c.is_file():
            return c
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision and verify local TGK UI assets.")
    parser.add_argument("--source", type=Path, help="Local directory containing engine JPGs and Furore font.")
    parser.add_argument("--verify-only", action="store_true", help="Verify installed files without copying.")
    args = parser.parse_args()

    if args.source and not args.verify_only:
        src_root = args.source.resolve()
        if not src_root.exists():
            print(f"ERROR: source path does not exist: {src_root}", file=sys.stderr)
            return 2
        for rel_target, names, expected_sha in LOCAL_ASSET_MANIFEST:
            src = find_source_file(src_root, rel_target, names)
            if not src:
                print(f"MISSING in source: {rel_target}", file=sys.stderr)
                continue
            dst = STATIC_DIR / rel_target
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            actual = sha256_file(dst)
            status = "OK" if actual == expected_sha else f"SHA MISMATCH ({actual[:12]})"
            print(f"COPIED {rel_target} [{status}]")

    ok = True
    for rel_target, expected_sha in REDISTRIBUTABLE_FONTS:
        dst = STATIC_DIR / rel_target
        if not dst.is_file():
            print(f"FAIL missing redistributable font: {rel_target}", file=sys.stderr)
            ok = False
        elif sha256_file(dst) != expected_sha:
            print(f"FAIL sha mismatch on redistributable font: {rel_target}", file=sys.stderr)
            ok = False
        else:
            print(f"OK   redistributable {rel_target}")

    for rel_target, _, expected_sha in LOCAL_ASSET_MANIFEST:
        dst = STATIC_DIR / rel_target
        if not dst.is_file():
            print(f"MISS local asset: {rel_target}", file=sys.stderr)
            ok = False
        elif sha256_file(dst) != expected_sha:
            print(f"FAIL sha mismatch on local asset: {rel_target}", file=sys.stderr)
            ok = False
        else:
            print(f"OK   local {rel_target}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
