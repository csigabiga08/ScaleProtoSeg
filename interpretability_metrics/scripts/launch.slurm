#!/bin/bash
#SBATCH --job-name=prototype-metric
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail

if [[ -z "${CATALOG_PYTHON:-}" || ! -x "$CATALOG_PYTHON" ]]; then
  echo "Set CATALOG_PYTHON to the catalog environment's Python executable." >&2
  exit 2
fi

exec "$CATALOG_PYTHON" -m protocatalog.cli launch "$@"
