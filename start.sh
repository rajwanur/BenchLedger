#!/usr/bin/env bash
set -euo pipefail

HOST="${1:-127.0.0.1}"
PORT="${2:-8000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELINFO_BIN="${SCRIPT_DIR}/.venv/bin/modelinfo"

if [[ ! -x "${MODELINFO_BIN}" ]]; then
  echo "Virtual environment not found. Run: uv venv .venv && uv pip install --python .venv/bin/python -e 'backend[dev,collectors,web,llm]'" >&2
  exit 1
fi

exec "${MODELINFO_BIN}" serve --host "${HOST}" --port "${PORT}"
