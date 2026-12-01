# Common-pool screening records

These are the complete retained records for the pre-final shared-pool experiment.
`manifest.json` pins each archive and the original audited summaries. The pool
contains 37 distinct programs from all 256 proposals; the screening archives
retain every fixed budget, screening repetition, task and failure receipt.
The independent screening evaluation is drawn from author training data and is
separate from the 1,194 reserved final-test originals.

From the code repository root, after installing `requirements-cpu.txt` in Linux:

```bash
mkdir -p reproduction/common-pool
tar -xzf results/common-pool-screening-v1/pool-backup.tar.gz -C reproduction/common-pool
tar -xzf results/common-pool-screening-v1/screening-backup.tar.gz -C reproduction/common-pool
tar -xzf results/common-pool-screening-v1/prepare.tar.gz -C reproduction/common-pool
python scripts/analyze_pool_screening.py \
  --study reproduction/common-pool/screening \
  --prepare reproduction/common-pool/prepare \
  --output reproduction/common-pool/reanalysis
python scripts/plot_final_results.py \
  --screening reproduction/common-pool/reanalysis/summary.json \
  --output reproduction/common-pool/figures
```

Analysis checks recorded source hashes, recomputes selections, reprices all
16,576 saved routes, and recomputes the paired intervals. Expected primary
F minus E is +0.0484058 percentage points, crossed 95% interval
[-0.0264916, +0.1223704]. The predeclared critic gate is false. Timestamp and
analysis runtime fields change on reanalysis; scientific summaries must match.
Archive extraction and reanalysis passed in a new Linux directory with an
isolated CPU environment and the fixed evaluator source. Analysis took 63.09 s
and plotting 6.11 s, excluding archive extraction. Scientific summary fields
and the per-instance output matched exactly; timestamps/runtime were excluded
from the summary comparison. These are same-host measurements.

Use a new output for regeneration. Extracted `run.lock` and completion receipts
are historical evidence; they do not indicate active jobs. Do not overwrite
these original records with a new run or call their replay fresh training.
