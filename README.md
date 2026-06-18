# Looped LeWorldModel

A fork of [**LeWorldModel** (LeWM)](https://github.com/lucas-maes/le-wm) that adds a
**Looped Transformer** predictor — a weight-tied alternative to the standard transformer
predictor — and a small harness to compare `standard` vs `looped` across four control tasks.

Everything except the looped predictor ([`module.py`](module.py)) and the scripts under
[`scripts/`](scripts/) is inherited from the original LeWM release — see it for the paper,
pretrained checkpoints, datasets, and baselines.

## What this fork adds

Instead of stacking `depth` independent transformer blocks, the **looped** predictor reuses a
small inner block stack across `n_loops` iterations. The default `n_loops=6, block_depth=1` is
**compute-matched** to the standard `depth=6` baseline (same FLOPs) but shares weights, giving
~6× fewer predictor parameters. Knobs (`config/train/lewm.yaml` → `looped_predictor`):
`n_loops`, `block_depth` (1 = classic weight-tied), `input_injection` (re-add the input each
iteration). Selected at train time via `architecture=standard|looped`; the standard path is
unchanged.

## Install

Builds on [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) (envs,
planning, eval) and [stable-pretraining](https://github.com/galilai-group/stable-pretraining)
(training).

```bash
conda create -n lewm python=3.11 && conda activate lewm
uv pip install "stable-worldmodel[train,env] @ git+https://github.com/galilai-group/stable-worldmodel.git@06b1f4c" --no-build-isolation-package gym
```

## Data

Download the HDF5 datasets from [HuggingFace](https://huggingface.co/collections/quentinll/lewm),
decompress (`tar --zstd -xvf archive.tar.zst`), and place the `.h5` files under `$STABLEWM_HOME`
(defaults to the repo root). Dataset names are given without the `.h5` extension.

## Train

```bash
python train.py data=pusht                      # standard
python train.py data=pusht architecture=looped  # looped
# override any hyperparam from the CLI:
python train.py data=pusht architecture=looped looped_predictor.n_loops=12
```

`data=` ∈ `pusht | ogb (cube) | dmc (reacher) | tworoom`. Checkpoints are written to
`$STABLEWM_HOME/checkpoints/` each epoch. W&B logging is off by default; enable it by setting
`wandb.enabled=True` and your `entity`/`project` in [`config/train/lewm.yaml`](config/train/lewm.yaml).

## Evaluate

Set `policy` to a checkpoint path relative to `$STABLEWM_HOME/checkpoints/`, without the
`_object.ckpt` suffix:

```bash
python eval.py --config-name=pusht.yaml policy=pusht_looped/seed_0/pusht_looped_epoch_10
```

## Reproduce standard-vs-looped

Matrix: 4 tasks × 2 architectures × 3 seeds × 3 data fractions (100/50/10%), 10 epochs each.
Each per-task script loops all `SEEDS` (default `0 1 2`) and `FRACS` (default `100 50 10`).

```bash
# 1. Train everything (each script = 3 seeds × 3 fractions; override with SEEDS=/FRACS=)
for s in scripts/train/{pusht,cube,reacher,tworoom}_{standard,looped}.sh; do bash "$s"; done

# 2. Evaluate all checkpoints (caches metrics JSON; skips what's done) and aggregate
bash scripts/eval/eval_all.sh
python scripts/compare_eval.py            # -> comparison.md

# 3. Plot train/val curves (needs W&B logging enabled during training)
export WANDB_ENTITY=your_entity WANDB_PROJECT=your_project
bash scripts/plot/train_pusht.sh && bash scripts/plot/val_pusht.sh
```

`eval_all.sh` reads `TASKS/ARCHES/SEEDS/FRACS` env vars; `compare_eval.py` takes
`--tasks/--seeds/--epochs/--fracs` flags.

## Credits & License

Built on [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) (the model, training
objective, and eval pipeline). If you use LeWorldModel, please cite the original paper.
Released under the [MIT License](LICENSE), retaining the original LeWorldModel copyright.
