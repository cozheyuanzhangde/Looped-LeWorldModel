#!/usr/bin/env bash
# Evaluate every (task, arch, frac, seed, epoch) combo:
#   - 100% data: epochs 1, 5, 10
#   - 50% / 10% data: epoch 10 only
#   - seeds 0, 1, 2
# Skips combos whose metrics JSON already exists (re-run anytime to fill gaps).
#
# Optional env vars:
#   TASKS    default "pusht cube reacher tworoom"
#   ARCHES   default "standard looped"
#   FRACS    default "100 50 10"
#   SEEDS    default "0 1 2"
#   FORCE    set to 1 to ignore cached metrics and re-run everything
#   JOBS     concurrency cap for in-flight eval procs (default 1 = sequential).
#            Each eval needs ~10-15GB of GPU memory; raise JOBS only if your
#            GPU has room to run that many evals at once.
#   LOG_DIR  per-eval stdout/stderr log dir when JOBS>1 (default "logs/eval")
set -euo pipefail

cd "$(dirname "$0")/../.."

: "${TASKS:=pusht cube reacher tworoom}"
: "${ARCHES:=standard looped}"
: "${FRACS:=100 50 10}"
: "${SEEDS:=0 1 2}"
: "${FORCE:=0}"
: "${JOBS:=1}"
: "${LOG_DIR:=logs/eval}"

declare -A CFG_MAP=( [pusht]=pusht [cube]=cube [reacher]=reacher [tworoom]=tworoom )

# Forwarded extra args (e.g. hydra overrides) — captured once so we can reuse
# the same args for each backgrounded subshell.
EXTRA_ARGS=("$@")

mkdir -p "${LOG_DIR}"

total=0
skipped=0
queued=0
missing=0
running=0
launched=0

run_one() {
  local cfg="$1" run="$2" seed="$3" ep="$4"
  local tag="${run}_seed${seed}_ep${ep}"
  # unique hydra dir avoids collisions when many evals start the same second
  local hydra_dir="hydra_outputs/eval/${tag}_$$_$(date +%s%N)"

  if [ "${JOBS}" -gt 1 ]; then
    echo "[launch] ${tag}  -> ${LOG_DIR}/${tag}.log"
    python eval.py --config-name="${cfg}.yaml" \
      policy="${run}/seed_${seed}/${run}_epoch_${ep}" \
      hydra.run.dir="${hydra_dir}" \
      "${EXTRA_ARGS[@]}" \
      > "${LOG_DIR}/${tag}.log" 2>&1
  else
    echo "=========================================="
    echo "  eval ${run}  |  seed=${seed}  |  epoch=${ep}"
    echo "=========================================="
    python eval.py --config-name="${cfg}.yaml" \
      policy="${run}/seed_${seed}/${run}_epoch_${ep}" \
      hydra.run.dir="${hydra_dir}" \
      "${EXTRA_ARGS[@]}"
  fi
}

for task in ${TASKS}; do
  for arch in ${ARCHES}; do
    for frac in ${FRACS}; do
      if [ "${frac}" = "100" ]; then
        run="${task}_${arch}"
        epochs="1 5 10"
      else
        run="${task}_${arch}_data${frac}"
        epochs="10"
      fi
      cfg="${CFG_MAP[$task]}"

      for seed in ${SEEDS}; do
        for ep in ${epochs}; do
          total=$((total + 1))
          metrics="evals/${run}/seed_${seed}/${run}_epoch_${ep}_metrics.json"
          ckpt="checkpoints/${run}/seed_${seed}/${run}_epoch_${ep}_object.ckpt"

          if [ "${FORCE}" != "1" ] && [ -f "${metrics}" ]; then
            echo "[skip cached] ${run}/seed_${seed}/ep${ep}"
            skipped=$((skipped + 1))
            continue
          fi
          if [ ! -f "${ckpt}" ]; then
            echo "[skip no-ckpt] ${ckpt}"
            missing=$((missing + 1))
            continue
          fi

          if [ "${JOBS}" -gt 1 ]; then
            run_one "${cfg}" "${run}" "${seed}" "${ep}" &
            launched=$((launched + 1))
            running=$((running + 1))
            if [ "${running}" -ge "${JOBS}" ]; then
              wait -n
              running=$((running - 1))
            fi
          else
            run_one "${cfg}" "${run}" "${seed}" "${ep}"
            launched=$((launched + 1))
          fi
        done
      done
    done
  done
done

if [ "${JOBS}" -gt 1 ]; then
  wait
fi

echo ""
echo "summary: total=${total}  launched=${launched}  skipped(cached)=${skipped}  missing(no ckpt)=${missing}  jobs=${JOBS}"
