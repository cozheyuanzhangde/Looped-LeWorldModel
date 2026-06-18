#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python scripts/plot_train_loss.py tworoom_standard tworoom_looped --seeds 0 1 2 --smooth 50 --out plots/train_tworoom.png "$@"
