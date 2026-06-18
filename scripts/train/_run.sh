#!/usr/bin/env bash
# Train one (task, architecture) over seeds and data fractions, sequentially.
#
# Required env vars:
#   RUN_BASE   run name stem, e.g. "pusht_standard"
#   DATA       hydra `data=` value (pusht | ogb | dmc | tworoom)
#   ARCH       architecture: "standard" | "looped"
#
# Optional env vars:
#   SEEDS      space-separated seeds          (default "0 1 2")
#   FRACS      space-separated data fractions (default "100 50 10"; 100 = full)
#
# Any extra CLI args are forwarded to train.py, e.g.:
#   SEEDS="0" FRACS="100" bash scripts/train/pusht_looped.sh trainer.max_epochs=5
set -euo pipefail

cd "$(dirname "$0")/../.."

: "${RUN_BASE:?RUN_BASE must be set}"
: "${DATA:?DATA must be set}"
: "${ARCH:?ARCH must be set}"
: "${SEEDS:=0 1 2}"
: "${FRACS:=100 50 10}"

for SEED in ${SEEDS}; do
  for FRAC in ${FRACS}; do
    if [ "${FRAC}" = "100" ]; then
      RUN_NAME="${RUN_BASE}"
      DATA_FRACTION="1.0"
    else
      RUN_NAME="${RUN_BASE}_data${FRAC}"
      DATA_FRACTION="0.${FRAC}"
    fi
    echo "=========================================="
    echo "  ${RUN_NAME}  |  seed=${SEED}  |  data_fraction=${DATA_FRACTION}"
    echo "=========================================="
    python train.py data=${DATA} \
      architecture=${ARCH} \
      seed=${SEED} \
      data_fraction=${DATA_FRACTION} \
      output_model_name=${RUN_NAME} \
      subdir=${RUN_NAME}/seed_${SEED} \
      wandb.config.name=${RUN_NAME}__s${SEED} \
      wandb.config.id=${RUN_NAME}__s${SEED} \
      "$@"
  done
done
