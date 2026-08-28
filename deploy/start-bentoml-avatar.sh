#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

ENV_FILE="${ENV_FILE:-/etc/longcat-avatar-bentoml.env}"
if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29601}"
export RANK="${RANK:-0}"
export LOCAL_RANK="${LOCAL_RANK:-0}"
export WORLD_SIZE="${WORLD_SIZE:-1}"

BENTOML_PORT="${BENTOML_PORT:-8002}"
VENV_BENTOML="${REPO_DIR}/.venv/bin/bentoml"

if [[ ! -x "$VENV_BENTOML" ]]; then
  echo "bentoml not found at $VENV_BENTOML" >&2
  exit 1
fi

exec "$VENV_BENTOML" serve service.py:LongCatAvatarService --port "$BENTOML_PORT"
