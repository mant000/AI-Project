# Final-stage workflow

Status on 2 December 2026: preparation, common-pool generation and screening
completed and independently audited. Final methods and both analysis protocols
are ready for source/asset freezing; the 1,194 reserved final originals have not
yet been opened for evaluation at this source revision.
This document describes work in progress, not a final release.

## New development inputs and candidate pool

The source is the existing Joshi author training release. `DATA_ROOT` below has
`data/author_received/data/tsp/tsp50_train_concorde.txt` and its TSP100 counterpart.
Full source hashes are checked against `configs/final_source_files.json`.
For each size, source lines 200001–200008 are probe inputs, 200009–200040 are
screening inputs, and 200041–200072 are independent evaluation inputs. Identities
and exact/f32 coordinate hashes are excluded against the historical manifest.
No final source coordinates are used by these commands.

Use the Linux environments and pinned dependencies described in the README.
The preparation and analysis commands require the CPU environment; candidate
generation requires the GPU environment. Set the paths to existing assets:

```bash
export DATA_ROOT=/path/to/existing/runtime
export STUDY=/path/to/new/output-directory
export MODEL_MANIFEST=/path/to/model-manifest.json
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/prepare_screening_inputs.py --root "$DATA_ROOT" \
  --config configs/final_screening_v1.json --output "$STUDY/prepare"
python scripts/build_common_pool.py --config configs/final_screening_v1.json \
  --model-manifest "$MODEL_MANIFEST" --prepare "$STUDY/prepare" \
  --output "$STUDY/pool"
```

The manifest identifies the pinned Qwen snapshot, as produced by the existing
model download/registration script. Four seeds each generate 64 proposals.
Failed and duplicate proposals consume slots. Twelve manual formulas are tried
first; source and complete probe-route-vector deduplication retain at most 64
distinct rules in generation order, without selecting by quality. The frozen
pool and all prompts, generated tokens, failures and measured costs are saved.

## Equal-budget screening

Only start screening after pool completion and `pool_frozen.json` exist:

```bash
python scripts/run_pool_screening.py \
  --config configs/final_screening_execution_v1.json \
  --prepare "$STUDY/prepare" --pool "$STUDY/pool/pool_frozen.json" \
  --output "$STUDY/screening" --workers 8
python scripts/analyze_pool_screening.py --study "$STUDY/screening" \
  --prepare "$STUDY/prepare" --output "$STUDY/screening-analysis"
```

The execution config records a pre-screening clarification of the original
protocol: budgets account for solver-service CPU, including state-bank
construction, initialization, compilation, restoration and route validation.
Sorting, decisions, orchestration and I/O are reported separately. This is a
measured-cost replay experiment, not a hard wall-clock deadline comparison.
Each method pays its own logical costs even when the experiment reuses a cached
physical measurement.

Four screening-order seeds and four budget multipliers are retained; multiplier
4 is primary. Endpoint selection, fragment-assisted selection, random selection
and a nondeployable pool-wide oracle reference share the same pool. The
independent evaluation file is not opened until selections freeze. Report the
crossed screening-seed and size-stratified original-instance bootstrap interval;
do not treat solver repetitions as independent originals. Additional critic
training is conditional on the primary upper 95% bound being below zero with
negative mean contrasts on both sizes. GPU time has no former 3/8-hour cap;
the course deadline and time needed for final evaluation and reproduction remain
the practical limits.

The completed run retained 37 distinct rules from 256 generated outputs.
All 16,640 measurement tasks completed without solver failure; independent
analysis repriced 16,576 returned routes with zero cost discrepancy. The primary
F-minus-E mean was +0.048406 percentage points, crossed 95% interval
[-0.026492, +0.122370]. The predeclared benefit gate failed, so no additional
critic is trained. This decision is based on selection utility, not GPU limits.
The primary cap was 174.8474 solver-service CPU seconds: E spent 165.0016 seconds
and F spent 102.5826 seconds. These are equal caps, not equal realized costs.
The input allocation was 16 probe, 64 screening and 64 evaluation originals.

## Final evaluation and release checks

`freeze_final_methods.py` assembles all 69 historical lineages, four manual
rules and twelve primary E/F/random selections (four screening seeds per arm).
These 85 logical aliases reduce to 20 distinct arithmetic programs. The freeze
binds all evaluator/analysis sources, identity metadata and actual reference and
neural assets before final coordinates or costs are parsed.

`prepare_final_inputs.py` guards preparation of all 1,194 reserved originals.
`evaluate_final.py` runs five solver seeds, 200 sweeps, NN/2-opt/native-GLS and all
frozen programs, with exact TSPLIB EUC_2D pricing. `analyze_final.py` independently
checks coverage, routes, costs and the frozen F-minus-E test. Solver seeds are
averaged within each original, with all four screening repetitions retained.

Separate frozen runners evaluate LKH (one run, 1,000 trials), author LEHD greedy
and RRC10 (`evaluate_final_references.py`), and the historical fixed three-seed
NeuralDirect ensemble (`evaluate_final_neural.py`). LEHD retains the author's
continuous-distance RRC even on TSPLIB; returned routes are priced with the
integer EUC_2D objective. External methods use their own budgets, not an equal
compute claim. No model is selected or retrained from final outcomes.

`evaluate_final_timing.py` and `evaluate_final_neural_timing.py` use 138 originals
selected by identity metadata, five seeds and nested 1/5-second deadlines.
Execution is serial and CPU-affinity pinned. Initialization and online model
features/transfer/inference count inside the route clock; persistent model load
and synthetic warmup are reported separately. A full sweep including penalties
and snapshot is atomic: late operations are excluded and overruns reported.
Hard worker failure is terminal with all seed/deadline outcomes unavailable,
unknown costs retained as null and no outcome-based retry. Idle-host checks
may require a later resume. CPU and CUDA-assisted runs use different resources.

`analyze_final_supplements.py` requires all four supplement components, audits
hashes, coverage, routes, failures and cost scopes, and reports every frozen
method by source/size. Missing deadline routes are never imputed; complete-
original and explicitly available-only summaries have separate denominators.
Both this audit and the primary analysis must pass for evaluation acceptance.
`plot_final_results.py` plots audited screening and final primary contrasts.

The final release must also include the analysis and plotting commands,
accessible data/model assets, exact historical training-source references for
any retained training claims, a fresh-checkout reproduction record, the English
four-page report and a fixed public commit/tag. The release is not complete
merely because scripts pass tests.

An intermediate full candidate passed 63 tests on the pinned Linux CPU runtime.
The final source snapshot must pass the complete suite again after the added
failure/cost checks and supplement analyzer. Actual-backend smoke tests checked
24 LKH/LEHD routes, the NeuralDirect CPU/CUDA port, eight fixed-work neural
fixtures and 32 neural deadline records. These synthetic/development checks
do not constitute a completed real final evaluation.
