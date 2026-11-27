#!/usr/bin/env bash
# Run from a clean Linux checkout. Store the report outside the checkout.
set -uo pipefail

if (($# != 1)); then
    echo "Usage: bash scripts/release_gate.sh /absolute/path/to/report.tsv" >&2
    exit 2
fi
report=$1
sha=$(git rev-parse --verify HEAD) || exit 2
if [[ "$report" != /* || "$(uname -s)" != Linux || -n "$(git status --porcelain)" ]]; then
    echo "Use an absolute report path and a clean Linux checkout." >&2
    exit 2
fi
printf 'SHA\t%s\ncheck\tstatus\texit_or_reason\n' "$sha" > "$report" || exit 2
work=$(mktemp -d) || exit 2
trap 'rm -rf -- "$work"' EXIT
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1

result=0
record() {
    printf '%s\t%s\t%s\n' "$1" "$2" "$3" | tee -a "$report"
    if [[ "$2" != PASS ]]; then
        result=1
    fi
}

run() {
    local name=$1 code
    shift
    printf '\n--- %s ---\n' "$name"
    "$@"
    code=$?
    if ((code == 0)); then
        record "$name" PASS "$code"
    else
        record "$name" FAIL "$code"
    fi
    return "$code"
}

python_bin=${RELEASE_GATE_PYTHON:-python3.12}
venv_python="$work/venv/bin/python"
if command -v "$python_bin" >/dev/null &&
    "$python_bin" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    if run python_env "$python_bin" -m venv "$work/venv" &&
        [[ -x "$venv_python" ]] &&
        run dependencies "$venv_python" -m pip --disable-pip-version-check install -r requirements-dev.in; then
        run license_history "$venv_python" -B scripts/license_gate.py --check-git-history
        run lint "$venv_python" -m ruff check --no-cache .
        targets=(config contracts scripts)
        for dir in backend rag agent economics; do
            if [[ -d "$dir" ]]; then
                targets+=("$dir")
            fi
        done
        run types "$venv_python" -m mypy --cache-dir "$work/mypy" "${targets[@]}"
        run tests "$venv_python" -m pytest -p no:cacheprovider -v -m 'not external_pdf and not live_llm'
        run dependency_audit "$venv_python" -m pip_audit -r requirements.txt
        if [[ -f scripts/smoke.py ]]; then
            run fixture_http_smoke "$venv_python" scripts/smoke.py --local-loopback
        fi
    else
        record python_checks BLOCKED 'venv/dependency installation failed'
    fi
else
    record python_checks BLOCKED 'Python 3.12 unavailable'
fi

if [[ -f deploy/compose.yaml ]]; then
    if ! command -v docker >/dev/null || ! docker compose version >/dev/null; then
        record compose_config BLOCKED 'Docker Compose unavailable'
        record docker_build BLOCKED 'Docker Compose unavailable'
    else
        if run compose_config docker compose -f deploy/compose.yaml -f deploy/compose.customer.yaml \
            -f deploy/compose.prod.yaml config --quiet; then
            if docker info --format '{{.ServerVersion}}' >/dev/null; then
                run docker_build docker compose -f deploy/compose.yaml build --no-cache --pull digital-mechanic
            else
                record docker_build BLOCKED 'Docker daemon unavailable'
            fi
        else
            record docker_build BLOCKED 'Compose configuration failed'
        fi
    fi
fi

exit "$result"
