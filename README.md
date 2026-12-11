# State Feedback for Discovering TSP Heuristics

Hongye XU (72655146) · Group G042 · CS5491 Artificial Intelligence

**Final deliverables:** [English report (PDF)](https://github.com/mant000/AI-Project/blob/cs5491-final-report-v2/delivery/final-report-v2/GroupG042_Final.pdf)
· [editable Word report](https://github.com/mant000/AI-Project/blob/cs5491-final-report-v2/delivery/final-report-v2/final_report.docx)
· [code release `cs5491-final-v2`](https://github.com/mant000/AI-Project/tree/cs5491-final-v2).
The report has four body pages plus references. Report binaries use the separate
`cs5491-final-report-v2` tag and identify the fixed code revision.

Can search-state feedback improve an LLM-generated travelling salesman problem
(TSP) heuristic beyond feedback from complete tours? The generator proposes
edge-priority formulas for guided local search (GLS); complete-tour outcomes
select the surviving formulas. A selected arithmetic rule runs without an LLM.
The research progressed from learned action values and generator adaptation to
sustained rule fragments, then isolated screening utility with one shared
candidate pool. [Milestone commitments and final evidence](docs/milestone_to_final.md)
explain what was completed, what changed and why the conditional critic extension
was not triggered.

## Final result

Fragment feedback was denser and more correlated with sustained outcomes in the
mechanism study, but it did not produce a stable downstream benefit. In the
frozen final comparison, fragment-assisted screening (F) was slightly worse than
endpoint screening (E).

| Frozen method or selection | Mean final gap (%) ↓ |
|---|---:|
| Endpoint screening, E | 3.014077 |
| Fragment-assisted screening, F | 3.069369 |
| Random selection | 3.678296 |
| Native GLS, `d/(1+p)` | 3.178911 |

The primary **F−E difference is +0.055291 gap percentage points**. The 95%
interval resampling original instances is **[+0.040167, +0.070387]**; the separate
crossed sensitivity interval is **[+0.025256, +0.088615]**. The primary estimate
conditions on the four frozen selections from one candidate pool. It does not
establish a general disadvantage of state feedback across independently generated
pools or different architectures.

The panel contains **1,194 original instances**: 768 Joshi TSP50/100/200, 384 INViT
TSP100 and 42 EUC_2D TSPLIB instances up to 500 nodes. Five solver seeds average
within each original; E/F/random retain all four screening selections, including
duplicate programs. Arithmetic-rule GLS comparisons use 200 sweep equivalents;
NN and 2-opt baseline rows retain their own definitions. Methods, source/size
groups and logical aliases remain in the public tables.

Both original independent audits passed: **137,310 primary records** and
**57,000 supplementary records**. Five primary numerical-failure rows retain
marked nearest-neighbour fallbacks. CPU timing retains 30 failed deadline rows
from 15 trajectories on three originals, all with available last snapshots;
there are no missing CPU snapshots or hard worker failures. These timing failures
are distinct from primary fallbacks. Reference and NeuralDirect comparisons use
their own resources; the 1/5-second timing panel has 138 originals and is
descriptive. See [full tables and failure counts](results/final-evaluation-v1)
and [the delivery guide](docs/final_delivery.md).

## Reconstruct the final tables without a GPU

Use a new directory, Git and Python 3.10. This shortest path verifies saved
analysis hashes and the frozen source, restores the published result assets and
exports the complete tables. It needs no model weights or official source-data
download, and it does not solve tours or train models.

```bash
set -euo pipefail
git clone --depth 1 --branch cs5491-final-v2 https://github.com/mant000/AI-Project.git code
git clone --depth 1 --branch final-evaluation-assets-2026-12-03-v1 https://github.com/mant000/AI-Project.git assets
git -C assets fetch --depth 1 origin 6e924592286f97a0f2705f1e85bde60d335b8f8c
git -C assets checkout --detach 6e924592286f97a0f2705f1e85bde60d335b8f8c
git -C code rev-parse HEAD
python3.10 -m venv .venv
PY="$PWD/.venv/bin/python"
"$PY" code/reproduction/final-publication-v1/assemble_final_outputs_v1.py \
  --checkout assets --output assembled --extract-to expanded
"$PY" code/reproduction/reproduce_saved_results.py \
  --mode tables --expanded expanded --output reproduced-tables
```

Expected: `reproduced-tables/completed.json` has
`status: passed_saved_result_tables`. Its `tables/` directory contains all
physical and logical-alias tables, source/size breakdowns, timing denominators,
full values and costs. The six archives and every part are hash-checked during
assembly. The result asset commit remains
`6e924592286f97a0f2705f1e85bde60d335b8f8c`.
A local tables execution took 3.057 seconds, excluding preceding hash checks,
downloads and extraction; runtime depends on the machine.

For independent route repricing, use `--mode audit` after following the
[official input acquisition and CPU audit instructions](docs/final_delivery.md).
It rebuilds the 1,194-instance input panel, reruns both original frozen analyses
and plots, and compares all scientific/cost/coverage fields and per-route bytes.
It requires only `requirements-cpu.txt` and six verified official input files.
The public entry point selects an allowed CPU automatically and needs no private
collector receipt or original host paths.

```bash
"$PY" -m pip install -r code/requirements-cpu.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd code && "$PY" -m unittest discover -s tests)
(cd code && "$PY" -m unittest discover -s tests_delivery)
(cd code && "$PY" -m unittest discover -s reproduction/final-publication-v1 -p 'test_*.py')
```

The test groups contain 77 scientific/solver contracts, six delivery-entry
contracts and seven publication/accounting contracts. They do not replace the
complete saved-route audits. New solver executions, GPU discovery and model
training are optional workflows in [historical results](docs/historical_results.md)
and [training reproduction](docs/final_reproduction.md).

## Connect the report to its evidence

| Report item | Published evidence | Reproduction entry |
|---|---|---|
| Table 1: SFT/GRPO contrasts | `results/adaptation/`, `results/reproduction/progress/progress_summary.json` | `scripts/analyze_progress.py`; [historical Section 3](docs/historical_results.md#3-environment-and-result-analysis) |
| Table 2: references and fixed NeuralDirect | `results/final-evaluation-v1/all_physical_tables.json` | `reproduce_saved_results.py --mode tables`; `--mode audit` independently reprices saved routes |
| Table 3: common-pool screening | `results/common-pool-screening-v1/summary.json` and its three archives | `scripts/analyze_pool_screening.py`; [screening reproduction](docs/final_reproduction.md#recompute-the-completed-common-pool-screening) |
| Table 4: 1/5-second timing | `results/final-evaluation-v1/timing_arm_originals.json`, logical/physical tables | `reproduce_saved_results.py --mode tables` and `--mode audit` |
| Table 5: final source/size results | `results/final-evaluation-v1/all_logical_alias_tables.json`, original primary proof | `reproduce_saved_results.py --mode audit` |
| Figure 1: feedback density and persistent-outcome correlation | `results/discovery/analysis/mechanism_summary.json` | `scripts/analyze_results.py` then `scripts/plot_results.py`; [historical Section 3](docs/historical_results.md#3-environment-and-result-analysis) |
| Figure 2: F−E across screening budgets | `results/common-pool-screening-v1/summary.json` | Screening reanalysis and `scripts/plot_final_results.py`; exact report styling uses the [report rebuild](docs/final_delivery.md) |

The [report rebuild instructions](docs/final_delivery.md) identify the portable
source/input bundle, dependencies and licensed font requirements. Report rendering,
actual Word pagination and scientific result analysis are separate checks.

## Scope and repository map

The method/analysis freeze predates final data access. Scientific execution uses
`b8fd36b50f57ce8cff2da6b25f953a6f0cb73530`; the v2 code release adds clearer
delivery documentation and a saved-result reproduction entry without changing
those frozen scientific sources or replacing results. The original v1 releases
and [acceptance evidence](results/final-delivery-acceptance-v1/FINAL_DELIVERY_MANIFEST.json)
remain available.

All 28 owned models and historical training sources are public at
[`ac1d49e50db0317fae2f001c8175f73e35ac1517`](https://github.com/mant000/AI-Project/tree/ac1d49e50db0317fae2f001c8175f73e35ac1517).
Fifteen were retrained exactly from cached non-final labels on the same host/GPU;
the other 13 and raw-label regeneration were not rerun. The new critic was not
triggered because the prespecified screening-utility gate failed. Historical
negative results, invalid generations, numerical failures and failed acquisition
attempts remain retained. Cost ledgers separate physical work, aliases, nested
clocks and unknown durations; they are not a whole-project GPU-active total.

| Location | Purpose |
|---|---|
| `docs/final_delivery.md` | Fixed release identities, acquisition, saved-result audit and report reconstruction |
| `docs/milestone_to_final.md` | Milestone commitments, actual execution and limitations |
| `docs/historical_results.md` | Complete development-stage results and executable analysis/replay/discovery commands |
| `docs/final_reproduction.md` | Optional model acquisition, historical training and new solver execution |
| `reproduction/reproduce_saved_results.py` | Public tables/full-audit entry, without original operator receipts |
| `src/tsp/`, `scripts/`, `configs/` | Solvers, bounded arithmetic rules, experiments, original analyses and frozen configuration |
| `results/final-evaluation-v1/` | Complete tables, original audit proofs, failures and cost closeout |
| `results/common-pool-screening-v1/`, `results/final-method-freeze-v1/` | Screening archives and original pre-final freeze |
| `results/value_learning/`, `results/abc/`, `results/adaptation/`, `results/mechanism/`, `results/discovery/` | Historical labels, prompts, generations, branches, selection and outcomes |
| `results/interface_check/`, `results/reproduction/` | Retained response-interface failures and historical verification evidence |
