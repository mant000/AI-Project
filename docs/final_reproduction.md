# Fixed assets, training and evaluation reproduction

Status: **2 December 2026; independent final evaluation running**. Common-pool
screening is complete and did not pass the critic-training gate. Final quality,
complete costs/coverage, the final report and graded release tag remain pending.
Anonymous retrieval, 77 tests, historical analysis, frozen asset verification
and synthetic LKH solving passed in new directories on the same host. The
[retained receipts](../results/public-reproduction-v1/README.md) include failed
download evidence and the successful continuation. This
acceptance used a new isolated CPU environment and does not establish final
evaluation completion, full fresh retraining, or arbitrary-machine portability.
A separate GPU replay retrained all six Stage2 and nine dense teacher models
with 29 pinned packages installed into a new venv (`system-site-packages=false`).
All 612 tensors, 15 raw best-checkpoint files and training/selection/evaluation
metrics exactly matched the historical records. It used original cached
non-final labels on the same physical host and RTX3090; it did not regenerate
labels, retrain the remaining 13 models, or replace any frozen final asset.

The [milestone README](../README.md) retains the completed research results and
their limitations. The [final-stage workflow](final_stage_workflow.md) records
the screening protocol and pre-final design; its earlier preparation status is
historical. This guide describes the current public acquisition path and the
remaining acceptance steps.

## 1. Obtain fixed source/assets and the delivery records

Use Linux and an ASCII workspace path without spaces for the exact LKH build.
Run these commands from a new workspace. The evaluator repository itself has
`configs/`, `scripts/` and `src/` at its root; do not append `/implementation`.

```bash
set -euo pipefail
REPRO_ROOT="$PWD"
git clone --depth 1 https://github.com/mant000/AI-Project.git research-delivery
DELIVERY_ROOT="$REPRO_ROOT/research-delivery"
git -C "$DELIVERY_ROOT" rev-parse HEAD
test -f "$DELIVERY_ROOT/results/common-pool-screening-v1/manifest.json"
test -f "$DELIVERY_ROOT/results/final-method-freeze-v1/completed.json"

git clone --depth 1 https://github.com/mant000/AI-Project.git research-code
git -C research-code fetch --depth 1 origin b8fd36b50f57ce8cff2da6b25f953a6f0cb73530
git -C research-code checkout --detach b8fd36b50f57ce8cff2da6b25f953a6f0cb73530

git clone --depth 1 --single-branch --branch reproduction-assets-2026-12-02-v1 \
  https://github.com/mant000/AI-Project.git research-assets
git -C research-assets fetch --depth 1 origin ac1d49e50db0317fae2f001c8175f73e35ac1517
git -C research-assets checkout --detach ac1d49e50db0317fae2f001c8175f73e35ac1517
git -C research-code rev-parse HEAD
git -C research-assets rev-parse HEAD

CODE_ROOT="$REPRO_ROOT/research-code"
ASSET_ROOT="$REPRO_ROOT/research-assets"
PACKAGE="$ASSET_ROOT/reproduction"
RUNTIME_ROOT="$REPRO_ROOT/runtime"
TRAIN_WORK="$REPRO_ROOT/training-work"
MODEL_EXPORTS="$REPRO_ROOT/model-exports"
```

Expected checkout identities are exactly the two commits above. Asset identity
is pinned by `research-assets/asset_manifest.json`; a moving branch tip is not
the identity used here. The separate delivery checkout contains this guide and
the subsequently packaged screening/freeze records, which are absent from the
older evaluator commit. Retain its printed commit ID and the record hashes
checked below; it supplies no executable evaluator code. No credentials or authenticated download are required
by these commands. The separate anonymous acceptance run passed: both fixed
HTTPS checkouts, asset assembly, 417 source/input files, six bootstrap tests,
77 repository tests, both historical analyses and two synthetic LKH CPU fixtures.
The first official LEHD download timed out; its failure receipt was retained.
Retrying the same official URLs succeeded and all source/model hashes matched.
Actual primary-freeze checks passed for both the references and the three raw
NeuralDirect checkpoints. No final-test coordinates/results or GPU computation
were used by this acceptance run.

The asset commit contains 28 owned models: six Stage2 value models, nine dense
teachers, six history-ablation models, one SFT adapter and six GRPO adapters.
It also contains three original Stage2 Transformer checkpoints for the frozen
NeuralDirect evaluation. It does not distribute Qwen's full base model, the
LEHD checkpoint, a third-party LKH binary, or final-test results.

## 2. Set up the CPU environment and restore reference/model assets

The recorded Python is 3.10.8. CPU analysis uses the pinned requirements below.
Package installation on a new machine and its output must be retained as new
evidence; an old environment receipt does not certify the new environment.

```bash
python3.10 -m venv "$REPRO_ROOT/venv-cpu"
CPU_PY="$REPRO_ROOT/venv-cpu/bin/python"
"$CPU_PY" -m pip install -r "$CODE_ROOT/requirements-cpu.txt"
"$CPU_PY" -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

For exact LKH identity, the bootstrap requires the recorded Ubuntu 22.04 x86_64
toolchain: GCC 11.4.0, binutils 2.38 and glibc 2.35, with the exact package builds
and 13 toolchain-file hashes listed in `reproduction/bootstrap_lkh.py`.
Merely installing the newest packages with those major versions is insufficient.
The helper rejects mismatches and does not install or downgrade system packages.
A portable container/toolchain provisioning recipe is not yet supplied.

**Run bootstrap before any command creates `RUNTIME_ROOT`.** It deliberately
requires a nonexistent root outside the evaluator checkout. A failed bootstrap
retains diagnostics; a retry needs another new root, not deletion of evidence.

```bash
"$CPU_PY" "$PACKAGE/bootstrap_lkh.py" \
  --code "$CODE_ROOT" --root "$RUNTIME_ROOT"
mkdir -p "$RUNTIME_ROOT/tmp"
"$CPU_PY" "$ASSET_ROOT/assemble_assets.py" \
  --output "$ASSET_ROOT/assembled" --legacy-root "$RUNTIME_ROOT"
"$CPU_PY" "$CODE_ROOT/scripts/setup_references.py" --root "$RUNTIME_ROOT"

"$CPU_PY" "$CODE_ROOT/scripts/evaluate_final_references.py" \
  --root "$RUNTIME_ROOT" --describe-assets
"$CPU_PY" "$CODE_ROOT/scripts/evaluate_final_neural.py" \
  --legacy-root "$RUNTIME_ROOT" --describe-assets
```

Bootstrap downloads the pinned LKH source, verifies 168 source files, builds on
one CPU and accepts only binary SHA256
`230a41fe831568aeafd1d6938435038d0eb19591260a154408fad5eea9ddecef`.
Its receipts are under `runtime/operations/lkh-bootstrap-v1/`. The recorded
same-host build in a new directory took 41.356 seconds; this is not a runtime
promise for another machine. `setup_references.py` then downloads hash-pinned
LEHD files and reuses the verified LKH binary. It regenerates
`operations/reference-assets/{lehd,lkh}.json` for the new paths; the normalized
asset identity still binds the same source/model/binary bytes. The `tmp`
directory is necessary for the LKH solver wrapper.

Assembly verifies all parts before reconstructing the 113,495,085-byte
`assembled/own-trained-models-v1.tar.gz`, SHA256
`fbcc250e4b6840616b446545a26bcbb48c1b0f5ead8c74d2952d0a05d3b31118`.
It also restores the three hash-pinned raw checkpoints to
`runtime/checkpoints/stage2/training-v1/transformer-seed{101,202,303}/best.pt`.
The original final freeze uses **`--legacy-root`**, not an interchangeable
compact-model representation. Neither `--describe-assets` command loads a model
or opens final coordinates/results.

To obtain all 28 compact model exports without training:

```bash
"$CPU_PY" "$PACKAGE/portable_reproduce.py" extract-models \
  --work "$MODEL_EXPORTS" \
  --model-archive "$ASSET_ROOT/assembled/own-trained-models-v1.tar.gz"
```

Expected: `model-exports/trained_models/`, with the manifest and all 70 owned
payload files verified. `reproduction/model_training_map.json` maps each model
to its source, configuration and original checkpoint hash. Compact safetensors
preserve inference tensors; they do not provide the optimizer/RNG state needed
to resume all historical training. Model-only acquisition can omit LKH/LEHD,
but do not later run the strict bootstrap against an already created runtime.

## 3. Stage historical training inputs and inspect the plan

Use a separate fresh `TRAIN_WORK`; do not train over frozen evaluation assets.
Stage2 source is fixed at `a284c877caed5bcec0e39b74d520f5114175d8eb`.
Teacher/SFT/GRPO/history source is fixed at
`4df8d035200e9eb28c80c5e30709fd76d336d53f`. Both source archives are preserved
byte-for-byte. Their 417 source/input files include only non-final cached roles.

```bash
"$CPU_PY" "$PACKAGE/portable_reproduce.py" stage --work "$TRAIN_WORK"
"$CPU_PY" "$PACKAGE/portable_reproduce.py" preflight \
  --work "$TRAIN_WORK" --python "$CPU_PY"
"$CPU_PY" "$PACKAGE/portable_reproduce.py" plan \
  --work "$TRAIN_WORK" --python "$CPU_PY"
```

Expected: `training-work/reproduction-stage.json` with `staged_not_trained`,
then `portable-plan.json` with `source_inputs_verified_training_not_executed`.
The printed argv is the exact historical command for each named stage.
These actions verify files and print plans; they neither train nor certify CUDA.
Historical pip freezes are evidence and contain machine-local wheel paths; do
not install them blindly or source the archived `env.sh`.

## 4. Explicit retraining commands

The following commands perform real training when `--execute` is present. A
fresh run of all 28 models has **not** been claimed. Retain new environment,
attempt, checkpoint and metric records and compare every fixed seed, rather than
selecting the best seed or replacing the archived result.

The [GPU replay receipt](../results/public-reproduction-v1/gpu-retraining-summary.json)
and its hash-listed proof archive document the completed Stage2 (137.713 seconds)
and dense-teacher (87.569 seconds) replays. These are command wall times, not
measured GPU-active hours. All 15 optimizer/RNG resume checks also passed.
The archive retains the original intermediate run receipts; their comparison
was pending when written, and the separate comparison receipts contain the
subsequent successful result. The evidence scripts contain the recorded host's
paths; use the portable commands below for a new workspace.

```bash
python3.10 -m venv "$REPRO_ROOT/venv-gpu"
GPU_PY="$REPRO_ROOT/venv-gpu/bin/python"
"$GPU_PY" -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
  torch==2.1.2+cu121
"$GPU_PY" -m pip install -r "$PACKAGE/requirements-value.txt"
"$GPU_PY" -m pip check
"$GPU_PY" -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()"
"$CPU_PY" "$PACKAGE/portable_reproduce.py" preflight \
  --work "$TRAIN_WORK" --python "$GPU_PY"

"$CPU_PY" "$PACKAGE/portable_reproduce.py" run \
  --work "$TRAIN_WORK" --python "$GPU_PY" --stage stage2 --execute
"$CPU_PY" "$PACKAGE/portable_reproduce.py" run \
  --work "$TRAIN_WORK" --python "$GPU_PY" --stage teacher --execute
```

Stage2 fits all six MLP/Transformer models, seeds 101/202/303, on the saved 1,024
training and 256 validation states. Expected outputs include
`training-work/code/results/stage2/training-v1/summary.json`, epoch logs and
`training-work/checkpoints/stage2/training-v1/{mlp,transformer}-seed{101,202,303}/`.
The configuration uses up to 40 epochs, minimum 10, patience 8, batch 16 and
AdamW learning rate 3e-4; validation selects epochs. Teacher fits nine models
from saved labels and writes `code/results/teacher-v2/training-v1/summary.json`
and `checkpoints/teacher-v2/`. It requires all six newly produced raw Stage2
checkpoints for its comparisons.

History and GRPO also require the original normalized non-final project input.
Obtain the two full author training files via the pinned
[Joshi release](https://github.com/chaitjo/learning-tsp/tree/bb28f5795924d99f7e7d945695e884f8d1f7df45)
and place them at `author-training/data/tsp/tsp50_train_concorde.txt` and
`author-training/data/tsp/tsp100_train_concorde.txt` under `REPRO_ROOT`.
`configs/joshi_received_files.json` in the staged historical code pins their
whole-file bytes. The project originally received an author-file repack; an
anonymous fresh download of those complete files is a separate outstanding
acceptance check. The files themselves are not in the asset branch.

```bash
AUTHOR_ROOT="$REPRO_ROOT/author-training"
"$CPU_PY" "$PACKAGE/build_training_inputs.py" --code "$TRAIN_WORK/code" \
  --author-root "$AUTHOR_ROOT" \
  --output "$TRAIN_WORK/data/prepared/stage1/project_instances.jsonl"
"$CPU_PY" "$PACKAGE/build_training_inputs.py" --code "$TRAIN_WORK/code" \
  --author-root "$AUTHOR_ROOT" \
  --output "$TRAIN_WORK/data/prepared/stage1/project_instances.jsonl" --execute
"$CPU_PY" "$PACKAGE/portable_reproduce.py" run \
  --work "$TRAIN_WORK" --python "$GPU_PY" --stage history --execute
```

The first command prints a plan without reading geometry. The executed helper
checks both complete files, reconstructs 4,992 non-final inputs, and accepts only
SHA256 `43be012d1ec09a869b5071b10def2f90a1d55a1784f5ca819ddbdafb3fbab32f`.
Reconstruction from the existing verified author files passed on a new Linux
path. This is not a fresh author-download check or new training result.
History then fits six CPU models and writes
`code/results/history-ablation-v1/completed.json` and `checkpoints/history-ablation-v1/`.
Do not use old `run_stage1.sh`/`build_manifest.py` here: they also inspect later
final-source inputs outside this training-only reconstruction.

For SFT and GRPO, install the language runtime, verify the new environment with
the real QLoRA pilot, then train:

```bash
"$GPU_PY" -m pip install -r "$PACKAGE/requirements-language-base.txt"
"$CPU_PY" "$PACKAGE/portable_reproduce.py" run \
  --work "$TRAIN_WORK" --python "$GPU_PY" --stage training-environment --execute
"$GPU_PY" "$PACKAGE/portable_reproduce.py" fetch-qwen --work "$TRAIN_WORK" --execute
"$CPU_PY" "$PACKAGE/portable_reproduce.py" run \
  --work "$TRAIN_WORK" --python "$GPU_PY" --stage qlora-pilot --execute
"$CPU_PY" "$PACKAGE/portable_reproduce.py" run \
  --work "$TRAIN_WORK" --python "$GPU_PY" --stage sft --execute
for TRAIN_STAGE in grpo-terminal-701 grpo-terminal-702 grpo-terminal-703 \
                   grpo-state-701 grpo-state-702 grpo-state-703; do
  "$CPU_PY" "$PACKAGE/portable_reproduce.py" run \
    --work "$TRAIN_WORK" --python "$GPU_PY" --stage "$TRAIN_STAGE" --execute
done
```

The environment stage records PEFT 0.13.2/bitsandbytes 0.44.1 installation and
checks unchanged base packages. `fetch-qwen` downloads approximately 15GB from
`Qwen/Qwen2.5-Coder-7B-Instruct` revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242`, checks all four weight shards and writes
`training-work/artifacts/qwen_download.json`. Allow additional cache/checkpoint
space. The pilot must genuinely pass on this GPU before SFT proceeds.

Expected SFT outputs are `code/results/training/sft-v1/completed.json` and
`checkpoints/sft-v1/`; GRPO writes one `completed.json` and adapter directory per
terminal/state seed under `code/results/training/grpo-v1/` and
`checkpoints/grpo-v1/`. SFT uses the saved execution-checked grammar corpus and
two epochs; each GRPO run uses 12 fixed groups and the saved feedback bank.
The new SFT metadata records the newly trained adapter path. These commands
reconstruct training from retained study inputs, not end-to-end label/corpus
generation. A canonical comparison for newly regenerated labels is still
needed because original gzip timestamps, timings and parallel row order differ.

| Completed historical operation | Recorded host elapsed time; not GPU-active time |
|---|---:|
| Six Stage2 fits and validation | 235.16 s |
| Nine expanded teacher fits/evaluation | 108.59 s |
| Common SFT command, including validation/restoration | 1,122.17 s |
| Six GRPO commands, summed serial durations | 2,663.98 s |
| Frozen-model fragment discovery, 384 outputs | 1,148.79 s |

These are prior RTX3090/Xeon-host measurements, not fresh-retraining receipts or
performance guarantees. Downloads, setup and the history-ablation runtime are
not included in this table. Model loading and generation are nested within
command wall time; they must not be added again as extra GPU-hours.

## 5. Recompute historical results and figures now

These commands use the numeric records and non-final inputs already included in
the fixed evaluator checkout. They require the CPU environment, no model weights
and no final artifacts. Use new output paths for another run.

```bash
cd "$CODE_ROOT"
"$CPU_PY" -m unittest discover -s tests
"$CPU_PY" scripts/analyze_progress.py --output outputs/progress
"$CPU_PY" scripts/analyze_results.py --output outputs/analysis
"$CPU_PY" scripts/analyze_progress.py --replay --workers 4 --output outputs/progress_replay
"$CPU_PY" scripts/replay_solvers.py --workers 4 --output outputs/replay
"$CPU_PY" scripts/check_results.py \
  --analysis-proof outputs/analysis/analysis_verification.json \
  --replay-proof outputs/replay/replay_verification.json --output outputs/checks
"$CPU_PY" scripts/plot_results.py --analysis outputs/analysis --output outputs/figures
```

Expected analysis status is `passed`; progress checks 348 source records and
reprices 2,112 unique ABC/adaptation routes. Its optional replay recomputes those
2,112 solves. Fragment replay checks 1,536 reconstructed states, 2,560 exact
routes and six feedback branches. `outputs/checks/release_verification.json`
and `cost_ledger.json` describe the completed historical checks and their scope;
their filenames do not certify the still-running final release.

Plot outputs are `mechanism.{png,pdf,svg}`, `discovery_effects.{png,pdf,svg}` and
`figure_provenance.json`. Portable rendering uses DejaVu Serif. For the report,
add `--font-directory` pointing to licensed Times New Roman files named
`times.ttf`, `timesbd.ttf`, `timesi.ttf`, `timesbi.ttf`.
Recorded analysis/replay times were about 14/61 seconds on the rented host;
ABC/adaptation replay took about 38 seconds. Plotting time was not benchmarked.
The anonymous fresh-checkout run passed these record analyses and 77 tests;
its tests took 23.71 seconds. It did not rerun every historical solver replay
or establish numerical equality on a different physical host.

### Recompute the completed common-pool screening

The delivery checkout includes the complete non-final archives in
[common-pool-screening-v1](../results/common-pool-screening-v1/README.md) and the
three original files in [final-method-freeze-v1](../results/final-method-freeze-v1/README.md).
First check their bytes. This reads only screening records and freeze metadata,
not reserved final coordinates or results.

```bash
"$CPU_PY" - "$DELIVERY_ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1]) / 'results'
screen = root / 'common-pool-screening-v1'
manifest = json.loads((screen / 'manifest.json').read_text())
for name, spec in manifest['files'].items():
    path = screen / name
    assert path.stat().st_size == spec['bytes'], name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == spec['sha256'], name
freeze = root / 'final-method-freeze-v1'
complete = json.loads((freeze / 'completed.json').read_text())
for name, key, expected in [
    ('protocol_frozen.json', 'primary_freeze_sha256',
     'f8632ebd68ce0d2c0196cf8fead17fdc16af224276486a318827d3982665f6ad'),
    ('timing_frozen.json', 'timing_freeze_sha256',
     '6e2c8b1c5b11bb46ef99808e13541e8cb5be8caf1aeb172cd1a35600bd3fda46')]:
    assert complete[key] == expected
    assert hashlib.sha256((freeze / name).read_bytes()).hexdigest() == expected
assert complete['status'] == 'completed' and complete['final_data_opened'] is False
print('Screening archives and original freeze hashes verified')
print('screening_manifest_sha256=' + hashlib.sha256((screen / 'manifest.json').read_bytes()).hexdigest())
PY

SCREEN_REPLAY="$REPRO_ROOT/common-pool-replay"
mkdir "$SCREEN_REPLAY"
tar -xzf "$DELIVERY_ROOT/results/common-pool-screening-v1/pool-backup.tar.gz" -C "$SCREEN_REPLAY"
tar -xzf "$DELIVERY_ROOT/results/common-pool-screening-v1/screening-backup.tar.gz" -C "$SCREEN_REPLAY"
tar -xzf "$DELIVERY_ROOT/results/common-pool-screening-v1/prepare.tar.gz" -C "$SCREEN_REPLAY"
"$CPU_PY" "$CODE_ROOT/scripts/analyze_pool_screening.py" \
  --study "$SCREEN_REPLAY/screening" --prepare "$SCREEN_REPLAY/prepare" \
  --output "$SCREEN_REPLAY/reanalysis"
"$CPU_PY" "$CODE_ROOT/scripts/plot_final_results.py" \
  --screening "$SCREEN_REPLAY/reanalysis/summary.json" --output "$SCREEN_REPLAY/figures"
```

Expected: 16,576 routes repriced, `status: passed`, primary F minus E
+0.0484058 gap percentage points and crossed 95% interval
[−0.0264916, +0.1223704], with `screening_gate_passed: false`.
Additional critic training was **not triggered**. All 256 proposals, failed and
duplicate attempts, the 37 retained behaviors and every measured screening task
remain in the archives. Reanalysis writes `summary.json` and
`evaluation_instance_means.json`; plotting writes `screening_budget.{png,pdf,svg}`
and `figure_provenance.json`. Timestamp/runtime fields will change. A new-directory
replay using these archives and the fixed evaluator source passed with exact
scientific summaries and per-instance bytes: analysis 63.09 seconds, plotting
6.11 seconds, excluding extraction. It does not regenerate the Qwen pool or
rerun training. Historical `run.lock` files are archived evidence.

## 6. Independent final pipeline

The production run uses the frozen evaluator commit above. Its 1,194 originals
comprise 768 Joshi, 384 INViT and 42 TSPLIB instances, with five solver seeds.
All 69 historical lineages, four manual rules and twelve common-pool E/F/random
selections remain logical aliases; duplicated programs share physical solves.
The primary final interval conditions on the four frozen selections; the
crossed interval is separately reported. Solver seeds average within originals.

The [source acquisition commands](final_source_acquisition.md) now provide all
six original complete files. Fresh official retrieval and reconstruction of the
identical 1,194-instance prepared panel passed. The original primary/timing
freeze and screening summary are included in the delivery paths above.
The primary evaluation/audit and all 17,910 external-reference records are
complete; neural and deadline supplements remain in progress. There is no
completed public final result bundle yet. Do not create replacement freezes
or substitute partial results.
The original primary protocol SHA256 is
`f8632ebd68ce0d2c0196cf8fead17fdc16af224276486a318827d3982665f6ad`.

After the original freeze passes the checks above, `RUNTIME_ROOT/data/` must contain the exact
source files required by [final_source_files.json](../configs/final_source_files.json)
and [final_reserved_manifest.csv](../configs/final_reserved_manifest.csv).
`GPU_PY` must be the checked CUDA environment from Section 4. Do not execute this
block until all six source files have passed the acquisition checks. The prepare command verifies original bytes
and refuses incomplete inputs; the shell stops on its first failure.

```bash
set -euo pipefail
FINAL_OUT="$REPRO_ROOT/final-replay"
FREEZE="$DELIVERY_ROOT/results/final-method-freeze-v1/protocol_frozen.json"
TIMING_FREEZE="$DELIVERY_ROOT/results/final-method-freeze-v1/timing_frozen.json"
PREPARED="$FINAL_OUT/prepared"
test -f "$DELIVERY_ROOT/results/final-method-freeze-v1/completed.json" || exit 1
test -f "$FREEZE" && test -f "$TIMING_FREEZE" || exit 1
test -f "$DELIVERY_ROOT/results/common-pool-screening-v1/summary.json" || exit 1
cd "$CODE_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$CPU_PY" scripts/prepare_final_inputs.py --root "$RUNTIME_ROOT" \
  --manifest configs/final_reserved_manifest.csv --freeze "$FREEZE" --output "$PREPARED"
"$CPU_PY" scripts/evaluate_final.py --prepared "$PREPARED" --freeze "$FREEZE" \
  --output "$FINAL_OUT/exact" --workers 4
"$CPU_PY" scripts/analyze_final.py --prepared "$PREPARED" --study "$FINAL_OUT/exact" \
  --freeze "$FREEZE" --output "$FINAL_OUT/analysis"
"$GPU_PY" scripts/evaluate_final_references.py --root "$RUNTIME_ROOT" \
  --prepared "$PREPARED" --freeze "$FREEZE" --output "$FINAL_OUT/references"
"$GPU_PY" scripts/evaluate_final_neural.py --legacy-root "$RUNTIME_ROOT" \
  --prepared "$PREPARED" --freeze "$FREEZE" --output "$FINAL_OUT/neural"
"$GPU_PY" scripts/evaluate_final_neural_timing.py --legacy-root "$RUNTIME_ROOT" \
  --prepared "$PREPARED" --freeze "$FREEZE" --timing-freeze "$TIMING_FREEZE" \
  --manifest configs/final_reserved_manifest.csv --output "$FINAL_OUT/neural-timing"
"$CPU_PY" scripts/evaluate_final_timing.py --prepared "$PREPARED" --freeze "$FREEZE" \
  --timing-freeze "$TIMING_FREEZE" --manifest configs/final_reserved_manifest.csv \
  --output "$FINAL_OUT/timing"
"$CPU_PY" scripts/analyze_final_supplements.py --prepared "$PREPARED" --freeze "$FREEZE" \
  --timing-freeze "$TIMING_FREEZE" --references "$FINAL_OUT/references" \
  --neural-fixed-work "$FINAL_OUT/neural" --cpu-timing "$FINAL_OUT/timing" \
  --neural-timing "$FINAL_OUT/neural-timing" --output "$FINAL_OUT/supplement-analysis"
"$CPU_PY" scripts/plot_final_results.py --screening "$DELIVERY_ROOT/results/common-pool-screening-v1/summary.json" \
  --final-analysis "$FINAL_OUT/analysis" --output "$FINAL_OUT/figures"
```

Each stage must exit successfully before continuing. Expected completed artifacts
include runner `completed.json` records, both analysis directories' `summary.json`
and `verification.json`, and `screening_budget`/`final_source_contrasts` figures
in PNG/PDF/SVG with plotting provenance. These are acceptance targets; no final
quality numbers or successful final completion are asserted here.

LKH retains `RUNS=1, MAX_TRIALS=1000`; LEHD uses author greedy/RRC10, each on its
own budget. They are not compute-matched to 200 GLS sweeps or 1/5-second timing.
For TSPLIB, LKH/GLS search integer EUC_2D, while LEHD normalizes coordinates,
searches with continuous RRC and returns a route independently repriced on the
original integer objective. The 138-original timing panel retains all five
seeds, nested deadlines, late atomic operations and unavailable snapshots.
Online feature/inference costs are inside the route clock; persistent loading
and warm-up are separate. Failed fixed-work runs retain marked NN fallbacks;
missing timing observations remain unavailable. Final cost reporting must keep
worker service, loading, coordination and unknown interrupted costs separate.

## 7. Remaining delivery checks

- Retain the completed independent anonymous checkout/download/hash and CPU
  acceptance receipts, including the first download timeout and continuation.
- Delivery commit `22e3780748ede151554b89dd37007b8ea484e165` was anonymously
  downloaded and all 4,569 files matched the committed raw Git blobs, including
  the original freeze and screening records. Retain this proof and publish
  retain the completed exact final source acquisition/placement evidence and
  publish complete audited final outputs.
- Finish all final routes and both analyses, with complete five-seed denominators,
  explicit failures, unavailable timing rows and nonoverlapping cost scopes.
- Retain the completed independent GPU environment and 15-model replay receipts.
  The remaining 13 models and canonical regenerated-label comparison are still
  pending. Fresh full official author-file retrieval, both complete training
  member hashes and identical non-final normalized-input reconstruction passed
  separately; they do not replace the missing label/training replays.
- The [isolated exact-toolchain recipe](isolated_lkh_toolchain.md) completed
  single-suite base installation, normal apt package installation, both dpkg
  audits, all fixed toolchain hashes and a byte-identical public-source build.
  Its [retained evidence](../results/source-toolchain-reproduction-v1/README.md)
  distinguishes the failed first attempt and shared host kernel.
- Complete the four-page English report, result-to-figure checks, final README
  expected results/runtime, immutable final commit/tag and final acceptance.
