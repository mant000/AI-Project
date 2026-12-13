# State Feedback for Discovering TSP Heuristics

Hongye XU (72655146) · Group G042 · CS5491 Artificial Intelligence

[Final report](https://github.com/mant000/AI-Project/blob/cs5491-final-report-v3/delivery/final-report-v3/GroupG042_Final.pdf) · [Code release](https://github.com/mant000/AI-Project/tree/cs5491-final-v3) · [Reproduction guide](docs/final_delivery.md)

This package contains the scientific code, frozen configurations, tests, public
reproduction tools and compact results. Large run records, models and old report
previews are retrieved separately from fixed public releases. The
[source inventory](SOURCE_INVENTORY.json) identifies those releases; the
[historical guide](docs/historical_results.md) restores complete development records.

## Research result

We studied whether search-state feedback helps an LLM discover better travelling
salesman problem heuristics. After action-value learning, generator adaptation
and a fragment mechanism study, the final experiment compared screening methods
on one shared candidate pool. Selected rules run without LLM inference. The final
pool used frozen base Qwen without the earlier SFT/GRPO adapters; E and F selected
rules from the manual portion of the mixed pool.

| Frozen selection / method | Mean final gap (%) ↓ |
|---|---:|
| Endpoint screening (E) | 3.014077 |
| Fragment-assisted screening (F) | 3.069369 |
| Random selection | 3.678296 |
| Native GLS, `d/(1+p)` | 3.178911 |

F−E was **+0.055291 percentage points**: the original-instance 95% interval was
**[+0.040167, +0.070387]**, and the crossed sensitivity interval was
**[+0.025256, +0.088615]**. F was slightly worse in this frozen pool. This is a
conditional negative result, not a general verdict on state feedback.

The panel has 1,194 original instances, five solver seeds and all four screening
selections, including duplicate programs. Both full audits passed: 137,310
primary and 57,000 supplementary records. Five primary numerical failures retain
marked NN fallbacks. CPU timing retains 30 failed deadline rows from 15
trajectories, all with last snapshots and no replacement or retry. These are
separate workloads. See [values](results/final-evaluation-v1/full_values.json),
[failure counts](results/final-evaluation-v1/final_failure_counts.json) and
[milestone commitments](docs/milestone_to_final.md).

## Rebuild the tables

Use Python 3.10 and Git. Either clone the fixed code tag below, or unpack the code
ZIP into `code/` and skip its clone command. The code directory needs no `.git`.
These commands use a Linux shell; the same Python entry points accept Windows paths.

```bash
set -euo pipefail
git clone --depth 1 --branch cs5491-final-v3 https://github.com/mant000/AI-Project.git code
git clone --depth 1 --branch final-evaluation-assets-2026-12-03-v1 https://github.com/mant000/AI-Project.git assets
git -C assets fetch --depth 1 origin 6e924592286f97a0f2705f1e85bde60d335b8f8c
git -C assets checkout --detach 6e924592286f97a0f2705f1e85bde60d335b8f8c
python3.10 code/reproduction/final-publication-v1/assemble_final_outputs_v1.py --checkout assets --output assembled --extract-to expanded
python3.10 code/reproduction/reproduce_saved_results.py --mode tables --expanded expanded --output reproduced-tables
```

Expected: `reproduced-tables/completed.json` reports
`passed_saved_result_tables`. The standard-library workflow checks frozen source
and result hashes, then exports every physical/logical-alias and source/size
table. It does not train or solve tours. The six archives total about 108 MB;
allow several GB and at least 30,000 free inodes for extraction and analysis.

The [delivery guide](docs/final_delivery.md) gives CPU route repricing, official
input acquisition, report rendering and test commands. It also works from the
ZIP without a local Git checkout.

## Report evidence

| Item | Reproduction path |
|---|---|
| Table 1: SFT/GRPO | Restore the fixed history tree; run `scripts/analyze_progress.py` as documented in [historical results](docs/historical_results.md). |
| Table 2: references / NeuralDirect | `reproduce_saved_results.py --mode tables`; `--mode audit` independently reprices the saved routes. |
| Table 3: common-pool screening | Restore the screening archives and run `scripts/analyze_pool_screening.py`; see [training and screening reproduction](docs/final_reproduction.md). |
| Table 4: 1/5-second timing | The same tables/audit entry points retain all aliases, failures and timing denominators. |
| Table 5: source/size results | The same tables/audit entry points retain every original and all five seeds. |
| Figure 1: feedback mechanism | In the restored history tree, run `scripts/analyze_results.py` and `scripts/plot_results.py`. |
| Figure 2: screening budgets | `scripts/plot_final_results.py` uses the included summary; [screening reanalysis and plotting commands](docs/final_reproduction.md#recompute-the-completed-common-pool-screening) rebuild it from retained measurements. |

The report-input archive restores the full report builder and its checked inputs;
[report rendering](docs/final_delivery.md#rebuild-the-report) reproduces the exact
presentation of these five tables and two figures.

## What is included

`src/`, `scripts/` and `configs/` preserve the scientific implementation, including
all 21 files checked by the original final freeze. `tests/`, `tests_delivery/` and
the acquisition/export tests cover 77 + 6 + 9 + 3 contracts. `reproduction/`
contains the current acquisition, saved-result and report tools. `results/`
contains compact results, freezes and explicitly dated acceptance evidence.

[Historical model/training instructions](docs/final_reproduction.md) retrieve all
28 owned models and the original training sources. Fifteen models were exactly
retrained using cached non-final labels on the same host/GPU; the other 13 and raw
label regeneration were not rerun. The conditional critic was not triggered
because its predeclared utility gate failed. [Costs](results/final-evaluation-v1/final_cost_closeout.json)
retain measured scopes and unknown work, without a project-total GPU-hours claim.

The v3 change is packaging and report presentation. It preserves the frozen
scientific execution `b8fd36b50f57ce8cff2da6b25f953a6f0cb73530`, all results,
negative findings and earlier immutable releases.
