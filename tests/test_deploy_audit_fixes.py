from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_BASE = REPO_ROOT / "deploy" / "compose.yaml"
COMPOSE_PROD = REPO_ROOT / "deploy" / "compose.prod.yaml"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _parse_service_scalars(compose_path: Path) -> dict[str, dict[str, str]]:
    """Parse top-level scalar fields for each service under `services:`."""
    services: dict[str, dict[str, str]] = {}
    in_services = False
    current_service: str | None = None

    for raw_line in compose_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        stripped = raw_line.strip()

        if indent == 0:
            in_services = stripped == "services:"
            current_service = None
            continue

        if not in_services:
            continue

        if indent == 2 and stripped.endswith(":"):
            service_name = stripped[:-1].strip()
            current_service = service_name
            services.setdefault(service_name, {})
            continue

        if indent == 4 and current_service is not None and ":" in stripped:
            key, value = stripped.split(":", 1)
            cleaned_value = value.strip().strip("\"'")
            if cleaned_value:
                services[current_service][key.strip()] = cleaned_value

    return services


def test_compose_base_service_resource_limits() -> None:
    services = _parse_service_scalars(COMPOSE_BASE)

    digital_mechanic = services["digital-mechanic"]
    assert digital_mechanic["mem_limit"] == "2g"
    assert float(digital_mechanic["cpus"]) == 2.0
    assert int(digital_mechanic["pids_limit"]) == 256

    ingest = services["ingest"]
    assert ingest["mem_limit"] == "4g"
    assert float(ingest["cpus"]) == 2.0
    assert int(ingest["pids_limit"]) == 256


def test_compose_prod_service_resource_limits() -> None:
    services = _parse_service_scalars(COMPOSE_PROD)

    caddy = services["caddy"]
    assert caddy["mem_limit"] == "512m"
    assert float(caddy["cpus"]) == 1.0
    assert int(caddy["pids_limit"]) == 128

    backup = services["backup"]
    assert backup["mem_limit"] == "512m"
    assert float(backup["cpus"]) == 0.5
    assert int(backup["pids_limit"]) == 128


def test_ci_validates_prod_and_auth_compose_overlays() -> None:
    content = CI_WORKFLOW.read_text(encoding="utf-8")

    assert "docker compose -f deploy/compose.yaml config --quiet" in content
    assert (
        "docker compose -f deploy/compose.yaml -f deploy/compose.prod.yaml "
        "config --quiet"
    ) in content
    assert re.search(
        r"DM_BASIC_AUTH_USER=\S+\s+DM_BASIC_AUTH_HASH='[^']+'\s+"
        r"docker compose -f deploy/compose\.yaml "
        r"-f deploy/compose\.prod\.yaml "
        r"-f deploy/compose\.auth\.yaml config --quiet",
        content,
    )
