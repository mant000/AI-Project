# Retrieve the original final sources

First set up `HISTORY_ROOT`, `DELIVERY_ROOT`, `CODE_ROOT`, `CPU_PY` and
`RUNTIME_ROOT` as in [the reproduction guide](final_reproduction.md). The
standard-library helper is included in the compact code package and in that
restored historical tree, with its
recorded SHA256 `306811365375fe7e25fb0cd97dc8aba2ccbacf6da4143558592bf2369b288a0e`.
It pins the original freeze and three metadata files. Seven synthetic contracts
and an actual complete official acquisition passed. The
[acceptance receipts](../results/source-toolchain-reproduction-v1/README.md)
also document new-directory preparation of the identical 1,194-instance panel.

These commands add the six data files to the same runtime used for restored
models/references; no already-present different file is overwritten. Use new
receipt names for every attempt and run only one acquisition writer at a time.

```bash
set -euo pipefail
INPUT_TOOL="$DELIVERY_ROOT/reproduction/final-inputs-v1/fetch_final_sources.py"
FREEZE="$DELIVERY_ROOT/results/final-method-freeze-v1/protocol_frozen.json"
mkdir -p "$REPRO_ROOT/input-evidence"
"$CPU_PY" "$INPUT_TOOL" plan --code "$CODE_ROOT" --freeze "$FREEZE" \
  --root "$RUNTIME_ROOT" --output "$REPRO_ROOT/input-evidence/plan.json"
"$CPU_PY" "$INPUT_TOOL" fetch --execute --code "$CODE_ROOT" --freeze "$FREEZE" \
  --root "$RUNTIME_ROOT" --output "$REPRO_ROOT/input-evidence/attempt01.json"
"$CPU_PY" "$INPUT_TOOL" verify --code "$CODE_ROOT" --freeze "$FREEZE" \
  --root "$RUNTIME_ROOT" --output "$REPRO_ROOT/input-evidence/six-source-verification.json"
```

Expected: `all_selected_frozen_inputs_verified`, action `verify`, six records
each with `verified: true`. The preparer subsequently checks all file hashes
again before reading the fixed coordinates. Source paths, exact sizes and
hashes are printed by `plan` and pinned in
[final_source_files.json](../configs/final_source_files.json).

Joshi's author release is Google Drive ID `152mpCze-v4d0m9kdsCeVkLdHFkjeDeF5`;
INViT's is `1meYCOULaX_ckosg46Bv1rK8f5sbxMHHV`. The helper follows only official
HTTPS hosts. The full Joshi carrier is 5.84 GB compressed; no smaller official
standalone test download was established. Its three complete test files are
installed under `data/author_received/data/tsp/`. INViT's complete 163,193,312-byte
ZIP remains `data/raw/INViT_data.zip`. The official 2,024,677-byte TSPLIB archive
remains `data/raw/ALL_tsp.tar.gz`. The helper derives the 42-entry, 812-byte
`data/raw/tsplib_best_known.json` from the official reference page, then checks
its original frozen hash. Do not repack the archives.

Failed requests remain failed receipts. A new `fetch` attempt may reuse verified
complete files or resume a source-identified, hash-checked `.part` prefix; use a
new `--output` name. Exact HTTP Content-Range is required before appending.
On the recorded server Google connections timed out with zero downloaded bytes.
The successful fallback ran this same helper on the Windows host's normal
network, copied the fresh bytes to a new Linux runtime, and checked them again.
No network credential is needed in the command. If transferring the complete
Joshi carrier yourself, import and verify it with:

```bash
"$CPU_PY" "$INPUT_TOOL" fetch --execute --select joshi \
  --joshi-archive /absolute/path/to/newly-downloaded/tsp-data.tar.gz \
  --code "$CODE_ROOT" --freeze "$FREEZE" --root "$RUNTIME_ROOT" \
  --output "$REPRO_ROOT/input-evidence/import01.json"
```

Record the actual official download URL, whole carrier bytes/hash and transfer
hashes. Import alone establishes source identity, not fresh official retrieval.
The recorded new carrier hash is given in the acceptance receipt; the three
test-member hashes are the original frozen identities. Retain the full carrier
if later reconstructing non-final training inputs, whose two full training
members require an additional 8.94 GB. Acquisition does not train or solve tours.

The same newly downloaded carrier has now passed both complete training-member
hashes, gzip CRC and reconstruction of the original 4,992 non-final normalized
inputs. The normalized SHA is
`43be012d1ec09a869b5071b10def2f90a1d55a1784f5ca819ddbdafb3fbab32f`.
This does not regenerate state/action labels or train a model. To repeat the
training-only extraction after the six-source verification:

```bash
REPRO_CPU=$("$CPU_PY" -c 'import os; print(min(os.sched_getaffinity(0)))')
"$CPU_PY" "$DELIVERY_ROOT/reproduction/final-inputs-v1/verify_author_training_carrier.py" \
  extract --execute --cpu "$REPRO_CPU" \
  --carrier "$RUNTIME_ROOT/data/raw/tsp-data.tar.gz" \
  --metadata "$DELIVERY_ROOT/reproduction/final-inputs-v1/author-training-source-metadata-v1.json" \
  --six-source-receipt "$REPRO_ROOT/input-evidence/six-source-verification.json" \
  --output "$REPRO_ROOT/fresh-author-train"
```

The new output must be absent; its parent must exist. This verifier pins the
newly measured carrier SHA above and both historical whole training-file hashes,
requires enough free storage and 50,000 free inodes, and publishes only after
both complete member hashes and gzip CRC pass. The two files appear under
`fresh-author-train/data/tsp/`. Pass `fresh-author-train` as `--author-root` to
the asset package's `build_training_inputs.py` command in Section 3 of the main
guide. Its historical normalization source comes from the restored fixed
training-source archive, not the newer evaluator checkout.
