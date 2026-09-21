# Code for "physics-grounded multi-scale CNN-FDA-Transformer for
# train-induced vibration event detection"

This repository accompanies the revised manuscript and contains the
implementation of the proposed model, together with the partition manifest used
for every reported run.

## What is released

| Directory | Contents |
|---|---|
| `code/src/models/` | the proposed model (`mscnn_transformer.py`) and its frequency-domain module (`freq_attention.py`) |
| `code/src/` | data loaders, the window dataset, the masked-signal pretraining head, the composite loss, the trainer and the evaluator |
| `code/scripts/` | self-supervised pretraining, supervised training and evaluation, the band-pass preprocessing step, and the partition audit |
| `code/config/` | `config_gpu.yaml` - every hyperparameter reported in the paper |
| `splits/` | the event-grouped, site-stratified partition manifest used for every reported run, with its audit |

This release contains the code for the proposed model only. The baseline
comparison, the component ablation, the transfer folds and the event-level suite
are reported in the paper; their per-window predictions and result tables are not
part of this repository.

## What is not included, and why

**The raw field recordings are not redistributed.** They were acquired at
vibration-sensitive receptors - building floors, ground-level receptors and a
tunnel wall - on operational urban rail infrastructure, under contract with the
infrastructure owners, and they form part of the measurement basis for the
environmental-vibration assessment of those receptors. They identify the
assessed locations and their vibration levels, and the authors do not hold the
rights to redistribute them. Retraining therefore requires the field records.

**The window bank is not redistributed either**, for the same reason: it is a
derived form of the recordings. A synthetic bank is generated locally instead
(see below), so that the pipeline can be exercised end to end without field data.

## Requirements

Python 3.9 or later, with `torch`, `numpy`, `scipy`, `pandas`, `scikit-learn`
and `pyyaml`. The code runs on CPU or on a single GPU.

## Input data contract

The entry points under `code/scripts/` resolve their inputs relative to
`<repo>/code`, so the expected layout is

    <repo>/code/config/config_gpu.yaml
    <repo>/code/outputs/revision_splits/window_bank.pkl
    <repo>/code/outputs/revision_splits/split_event_grouped.pkl
    <repo>/code/outputs/revision_splits/raw_signals/
    <repo>/code/outputs/revision_checkpoints/

Run `python setup_layout.py` once to create this tree and place the released
partition manifest in it.

The released partition manifest is the one used for every reported result. The
script that builds the window bank from the field records is **not** part of
this release, because it reads recordings that are not redistributed.

`window_bank.pkl` is a pickled `dict` of equal-length arrays, one row per
sliding window:

| Key | Shape / dtype | Meaning |
|---|---|---|
| `windows` | `(N, 1024)` float32 | the window, after per-recording z-score normalisation |
| `labels` | `(N,)` int64 | 1 when at least 50 % of the window lies inside an annotated passage |
| `directions` | `(N,)` int8 | 0 / 1 / 2 (none / up / down) |
| `ev_ids` | `(N,)` int64 | annotated-passage identifier, `-1` for background; this is the grouping unit of the partition |
| `starts` | `(N,)` int64 | window start offset within its recording, in samples |
| `locations` | `(N,)` int64 | measurement-point index |

`split_event_grouped.pkl` is a pickled `dict` with keys `train`, `val`, `test`,
each an int64 array of row indices into the bank. Windows are cut at a hop of
256 samples (0.5 s) from signals resampled to 512 Hz.

## Running the pipeline

    python setup_layout.py                 # create the expected tree
    python make_synthetic_bank.py          # SYNTHETIC bank, so the code can run
    python smoke_test.py                   # trains 2 epochs and evaluates -> PASS

`smoke_test.py` exercises the released config, loaders, model, loss, trainer and
evaluator. It asserts the parameter count (390,873) and that the metrics come
out finite and in range. It does not reproduce the reported numbers.

With the field window bank in place, the full pipeline is

    cd code
    python scripts/run_pretrain.py --seeds "42 2024 2025 2026 2027"
    python scripts/run_event_grouped.py --seeds "42 2024 2025 2026 2027"

`rebuild_bank_hpf.py` performs the band-pass preprocessing step applied to the
bank before training; `audit_splits.py` re-derives the partition statistics
reported in the paper.

## Which module implements what

| Element | File |
|---|---|
| Proposed model | `src/models/mscnn_transformer.py` |
| Frequency-domain module | `src/models/freq_attention.py` |
| Multi-scale front end | `MultiScaleCNN` in `src/models/mscnn_transformer.py` |
| Encoder | `nn.TransformerEncoder`, 4 layers / 8 heads / FFN 256, same file |
| Composite loss | `src/losses.py` |
| Trainer | `src/trainer.py` |

## Layout of a run

Everything a run writes goes under `code/outputs/`, which is not tracked. The
partition manifest and the checkpoints live there, so a fresh clone needs
`setup_layout.py` before anything else.

## Licence

See `LICENSE`.
