#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: bash test.sh configs/{CUI|TDT}/config_{10p|20p}.json [checkpoint]" >&2
  exit 2
fi
CONFIG="$1"
CHECKPOINT="${2:-}"

cd "${SCRIPT_DIR}"
if [[ -n "${CHECKPOINT}" ]]; then
  python test.py --config "${CONFIG}" --checkpoint "${CHECKPOINT}" --split test
else
  python test.py --config "${CONFIG}" --split test
fi
