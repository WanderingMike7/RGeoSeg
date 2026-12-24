#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: bash train.sh configs/{CUI|TDT}/config_{10p|20p}.json" >&2
  exit 2
fi
CONFIG="$1"

cd "${SCRIPT_DIR}"
python train.py --config "${CONFIG}"
