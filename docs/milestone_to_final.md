# From the milestone plan to the final study

The accepted milestone's Section 7 defined a smaller final-stage core: generate
one shared rule pool, compare endpoint and fragment-assisted screening under
matched CPU caps, and evaluate frozen selections on independent final data.
Training a new fragment-value critic was conditional on a screening-utility
gate. The core was completed; that gate failed. A negative comparison is a
completed experiment, not a missing deliverable.

The [milestone source release](https://github.com/mant000/AI-Project/tree/milestone-2026-11-19-v5)
preserves the earlier study. The [final delivery guide](final_delivery.md) gives
the fixed result assets, code identity, report identity and reproduction commands.
This document distinguishes what was promised, what was executed, and the
limits of the evidence.

## Section 7 commitments and evidence

| Milestone commitment | Execution and evidence | Scope or limitation |
|---|---|---|
| At most 256 proposals: four seeds × 64; failures and duplicates consume the budget. | All 256 outputs are retained; 124 were valid expressions. See `pool/completed.json` in the [pool archive](https://github.com/mant000/AI-Project/blob/6de2f7fe3e896d3bd827318e3a28431396f792a8/results/common-pool-screening-v1/pool-backup.tar.gz). | No extra generation was used to replace invalid outputs or obtain a preferred result. |
| Freeze up to 64 behaviorally distinct rules using discovery-only probes; retain a smaller pool if necessary. | Twelve manual rules precede generated candidates in a fixed order. Source and complete probe-route deduplication retained 37 behaviors on 16 probe originals. `pool/pool_frozen.json` records that quality ranking was not used. | The 37-rule pool is the resulting study population, not 64 independently generated rules. |
| Compare endpoint and fragment screening at equal CPU budgets, with random selection, held-out quality and pool-best regret. | Four caps and four screening-order seeds were evaluated. At the primary 174.8474 s cap, E spent 165.0016 and F 102.5826 solver-service CPU seconds. E/F/random gaps were 2.2332/2.2816/2.9767%; regrets were 0.0398/0.0883/0.7833 pp. See the [complete summary](../results/common-pool-screening-v1/summary.json). | The pre-outcome [execution amendment](../configs/final_screening_execution_v1.json) defines solver-service CPU, including F's bank construction; sorting and common orchestration are reported separately. Equal caps are not equal actual expenditure or hard-real-time stopping. The held-out pool-best is a nondeployable diagnostic oracle. |
| Use a small runtime pilot, then expand once to 64 screening and 64 evaluation originals if feasible. | `screening/budgets_frozen.json` in the [screening archive](https://github.com/mant000/AI-Project/blob/6de2f7fe3e896d3bd827318e3a28431396f792a8/results/common-pool-screening-v1/screening-backup.tar.gz) records a 16-screening-original pilot: 69.58 measured CPU s and a 288.14 s projected host duration with a twofold margin. Expansion used runtime only and retained 64 originals per role. | Evaluation inputs were still unopened at the expansion decision. Development quality was not inspected to decide whether to enlarge the experiment. |
| Freeze instances, pool, analysis and selections before held-out outcomes. | The [preparation archive](https://github.com/mant000/AI-Project/blob/6de2f7fe3e896d3bd827318e3a28431396f792a8/results/common-pool-screening-v1/prepare.tar.gz) verifies disjoint roles and exact/float32 coordinate exclusions against earlier studies. Pool, budget and selection freezes precede held-out evaluation; the [final freeze](../results/final-method-freeze-v1) precedes final data access. | Screening development data and the 1,194 final originals have different roles. Their gaps are not directly ranked as progress over time. |
| Train one critic architecture with three seeds only if screening reduces held-out regret, with its interval below zero and improvement at both sizes. | F−E was +0.0484058 pp, crossed 95% interval [−0.0264916, +0.1223704]; size contrasts were −0.0285755 pp at TSP50 and +0.1253871 pp at TSP100. The recorded gate is false. | Critic training, its one-epoch feasibility pilot and deployment calibration were not triggered. This decision follows insufficient utility evidence, not the earlier GPU-hour allowance. |
| Freeze the final method and seed aggregation, then evaluate independently. | Both original full audits passed: [137,310 primary records](../results/final-evaluation-v1/primary-original-verification.json) and [57,000 supplementary records](../results/final-evaluation-v1/supplements-original-verification.json). All methods, aliases and five solver seeds remain public. | Five primary fallback rows and 30 failed CPU deadline rows are retained in the [failure record](../results/final-evaluation-v1/final_failure_counts.json). They were not replaced by favorable reruns. |
| Reserve reproduction and writing, and account for resources. | Fixed public source/assets, deterministic analysis and report rebuilds, source acquisition, an isolated userspace LKH build, and 15 historical model replays have retained evidence. The [cost closeout](../results/final-evaluation-v1/final_cost_closeout.json) links 30 historical and 23 completed delivery scopes. | These clocks overlap in places; unknown values are explicit. They are not a measured whole-project GPU-active total. See [reproduction scope](final_reproduction.md). |

## How the original proposal changed

The assessed proposal, *Learning TSP Heuristic Programs from Search-State
Values*, was broader than the milestone's final-stage plan. Early action-value
labels were sparse, and their discovery feedback was usually tied. The study
therefore progressed from action values and generator adaptation to sustained
rule fragments, then to a common-pool experiment that isolates screening from
generation. The milestone already reported this progression and its negative
or inconclusive results.

Some original specifications were narrowed rather than completed literally:

- The first value-learning experiment labeled 1,024 states from 256 training
  originals, not all 4,096 training instances envisaged in the proposal.
- The adaptation study contains original-generator endpoint controls, SFT with
  endpoint/state feedback, and terminal/state GRPO crossed with inference
  feedback. Earlier frozen-generator A/B/C discovery used another study split.
  These are controlled comparisons, but not the proposal's full
  frozen/adapted × terminal/state factorial on one common split. In particular,
  the common adaptation study has original-A, not original-B. The archived
  `configs/main_control_v1.json` makes this explicit.
- MLP/GNN/Transformer and history-ablation models were trained and retained;
  they are not absent merely because the four-page report emphasizes the final
  question. The dense-teacher study also changed label coverage, so it is not a
  pure architecture-only causal comparison. Historical sources and all 28
  owned models are described in the [retrieval and training guide](final_reproduction.md).
- All 1,194 final originals have fixed-work evaluation and external references.
  The 1/5-second timing study uses its separately frozen 138-original panel.
  Neural timing uses an additional GPU, and LKH/LEHD use their own budgets.
- The estimated 10,000 local generations was a planning estimate, not a target
  that had to be exhausted. Actual output/token and cost scopes are retained.

These differences should not be described as completing every initial idea
unchanged. They also do not justify tuning methods against the now-open final
set. The final conclusion remains conditional on the frozen pool and selections:
denser fragment feedback did not yield a stable discovery or screening benefit,
and its final mean gap was slightly higher than endpoint screening.

## Response to the feasibility feedback

The proposal feedback asked for a minimum core, named hardware, measured pilots,
separate labeling/training/search costs, and a fallback before making adaptation
essential. The milestone supplied a frozen-generator core and conditional
extension on the existing RTX3090 24 GB, Xeon 6330 host with 14 vCPUs and 60 GB
RAM. Its measured generation pilot took 15.18 minutes with 8.26 GiB peak Torch
allocation; the final common-pool expansion was then based on measured CPU time.
The earlier small GPU-hour caps were subsequently relaxed by the user, while
the scientific utility gate remained in force.

The feedback also asked how state guidance enters decisions and how it is
bounded. The discovery protocols retain same-state parent/child examples and
select rules using actual complete-tour outcomes. Historical GRPO used
population-standardized group rewards and capped auxiliary state guidance at
`min(0.02, minimum positive distinct terminal-reward separation / 4)`, preventing
it from reversing distinct terminal-reward orderings. The source configurations,
training receipts and separate failure costs are available through the fixed
historical asset package linked in the reproduction guide.

Reproduction claims remain bounded: 15 models were retrained exactly from cached
non-final labels on the same host/GPU; the remaining 13 models and raw-label
regeneration were not rerun. New directories and isolated packages establish
those stated scopes, not an untested claim of full training on every fresh
machine. Report-table reconstruction, new solver execution and model retraining
are separate operations in the delivery documentation.
