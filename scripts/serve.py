"""CLI entrypoint launching the Digital Mechanic FastAPI HTTP server with uvicorn."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.api import create_app  # noqa: E402
from config.settings import Settings, get_settings  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser for the HTTP server launcher."""
    parser = argparse.ArgumentParser(
        description="Run the Digital Mechanic HTTP API server.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Bind host address (defaults to DM_HOST).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind TCP port (defaults to DM_PORT).",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Uvicorn and application log level (defaults to DM_LOG_LEVEL).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for local development.",
    )
    return parser


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(message)s",
        stream=sys.stdout,
        force=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse CLI options, build Settings, and serve the FastAPI application."""
    args = build_parser().parse_args(argv)
    settings: Settings = get_settings()

    host = args.host or settings.dm_host
    port = int(args.port) if args.port is not None else int(settings.dm_port)
    log_level = (args.log_level or settings.dm_log_level).lower()
    _configure_logging(log_level)

    if args.reload:
        uvicorn.run(
            "backend.api:create_app",
            factory=True,
            host=host,
            port=port,
            log_level=log_level,
            access_log=False,
            reload=True,
        )
        return 0

    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level=log_level,
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
