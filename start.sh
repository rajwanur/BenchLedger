#!/usr/bin/env bash
set -euo pipefail

HOST="127.0.0.1"
PORT="8000"
EXTRA_ARGS=()

for arg in "$@"; do
  case "${arg}" in
    --reload|--no-reload|--debug|--no-debug)
      EXTRA_ARGS+=("${arg}")
      ;;
    *)
      if [[ "${HOST}" == "127.0.0.1" ]]; then
        HOST="${arg}"
      elif [[ "${PORT}" == "8000" ]]; then
        PORT="${arg}"
      else
        EXTRA_ARGS+=("${arg}")
      fi
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLI_BIN="${SCRIPT_DIR}/.venv/bin/benchledger"
if [[ ! -x "${CLI_BIN}" ]]; then
  CLI_BIN="${SCRIPT_DIR}/.venv/bin/modelinfo"
fi

if [[ ! -x "${CLI_BIN}" ]]; then
  echo "Virtual environment not found. Run: uv venv .venv && uv pip install --python .venv/bin/python -e 'backend[dev,collectors,web,llm]'" >&2
  exit 1
fi

exec "${CLI_BIN}" serve --host "${HOST}" --port "${PORT}" "${EXTRA_ARGS[@]}"
