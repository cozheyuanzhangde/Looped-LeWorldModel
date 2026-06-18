#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python scripts/plot_val_loss.py cube_standard cube_looped --seeds 0 1 2 --out plots/val_cube.png "$@"
