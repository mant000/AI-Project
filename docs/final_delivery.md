# Reproduce the final report and code package

The two submitted deliverables are the four-page English report (plus references)
and the fixed code revision **`cs5491-final-v2`**. Report binaries are published
separately at **`cs5491-final-report-v2`**. The v2 work improves explanations,
reproduction entry points and packaging. It preserves the scientific execution
commit `b8fd36b50f57ce8cff2da6b25f953a6f0cb73530`, the original protocols and every
saved outcome. See [milestone commitments and scope changes](milestone_to_final.md).

Choose the operation you need:

| Operation | Inputs / resources | What it establishes |
|---|---|---|
| Restore published tables | Python standard library, fixed code and six result archives | Complete original audits and their output hashes; all physical/logical/source/size tables |
| Independently reprice saved routes | CPU packages and six official source files | New input panel, both original full analyses, scientific fields and route-metric bytes checked against the originals |
| Rebuild the report | Report packages, restored report-input archive and licensed fonts | PDF/DOCX content from audited inputs and the graded code SHA |
| Historical training or new solver execution | Separate CPU/GPU/model/toolchain setup | A new execution, with explicit environment and timing scope; not necessary for saved-route analysis |

The first three operations never train a model or run a new final solver
trajectory. The full final records contain 137,310 primary and 57,000 supplement
rows; retain all failures and missing-observation policies.

## 1. Restore assets and reconstruct every table

Commands below use a Linux shell and Python 3.10. Start in an empty working
directory; do not substitute the milestone tag. Table export and report rendering
also run on Windows with absolute paths and `python`. The full frozen scientific
test suite targets Linux (`resource` is required); use Linux or WSL for that suite.

```bash
mkdir cs5491-reproduction
cd cs5491-reproduction
git clone --depth 1 --branch cs5491-final-v2 https://github.com/mant000/AI-Project.git code
git clone --depth 1 --branch final-evaluation-assets-2026-12-03-v1 https://github.com/mant000/AI-Project.git assets
git -C assets fetch --depth 1 origin 6e924592286f97a0f2705f1e85bde60d335b8f8c
git -C assets checkout --detach 6e924592286f97a0f2705f1e85bde60d335b8f8c
python3.10 code/reproduction/final-publication-v1/assemble_final_outputs_v1.py --checkout assets --output assembled --extract-to expanded
python3.10 code/reproduction/reproduce_saved_results.py --mode tables --expanded expanded --output verification-tables
```

Expected: `verification-tables/completed.json` has
`status: passed_saved_result_tables`. `tables/verification.json` requires both
full original audits; `tables/full_values.json`, `all_physical_tables.json`,
`all_logical_alias_tables.json/.csv`, `timing_arm_originals.json` and
`full_cost_evidence.json` retain all methods, repetitions, sources and sizes.
The export stage took about 3 s on the Windows review host, excluding asset
download, extraction and initial hash checks. The six compressed archives total
about 108 MB. Extraction creates about 23,100 small files; allow several GB and
at least 30,000 free inodes for the restored results plus new analysis outputs.

Asset A is fixed at `6e924592286f97a0f2705f1e85bde60d335b8f8c`; catalog SHA256 is
`35c969d69778a81273c70fe4efd0917ac586af713fc0154d9f5902de2ec130c9`.
The assembler verifies every part and assembled archive and refuses changed
existing contents. The public entry point also checks the 21 frozen scientific
source files. It needs no private collector or original operator's download receipt.

## 2. Independently audit saved routes on CPU

Install only the scientific CPU environment. No Torch, GPU, model checkpoint,
LKH executable or exact historical compiler is needed to reprice saved tours.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements-cpu.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Retrieve the six original official data files, keeping their frozen hashes.
The official Joshi download is a 5.84 GB compressed carrier; no smaller official
standalone test download was established. This is a one-time acquisition rather
than model training. Allow additional disk space for extraction. The optional
8.94 GB training-member extraction is not needed here.

```bash
CODE_ROOT="$PWD/code"
RUNTIME_ROOT="$PWD/runtime"
INPUT_TOOL="$CODE_ROOT/reproduction/final-inputs-v1/fetch_final_sources.py"
FREEZE="$CODE_ROOT/results/final-method-freeze-v1/protocol_frozen.json"
mkdir -p "$RUNTIME_ROOT" evidence
python "$INPUT_TOOL" plan --code "$CODE_ROOT" --freeze "$FREEZE" --root "$RUNTIME_ROOT" --output evidence/source-plan.json
python "$INPUT_TOOL" fetch --execute --code "$CODE_ROOT" --freeze "$FREEZE" --root "$RUNTIME_ROOT" --output evidence/source-fetch-01.json
python "$INPUT_TOOL" verify --code "$CODE_ROOT" --freeze "$FREEZE" --root "$RUNTIME_ROOT" --output evidence/six-source-verification.json
python code/reproduction/reproduce_saved_results.py --mode audit --expanded expanded --runtime "$RUNTIME_ROOT" --output verification-audit
```

Source verification must report `all_selected_frozen_inputs_verified` with six
verified entries. For import from already downloaded official bytes, see
[source acquisition](final_source_acquisition.md); those byte checks establish
identity, not a claim of a new network download. Failed requests remain separate
receipts. Use a new evidence filename for any later acquisition attempt.

Expected: `verification-audit/completed.json` reports `passed_saved_result_audit`.
It builds the 1,194-original panel, runs both frozen independent analyses, compares
all scientific/cost/coverage fields except the two declared top-level run clocks,
requires byte-identical `instance_means.json` and `route_metrics.jsonl`, and
rebuilds plots under `figures/`. Each stage retains its command, exit code, time
and log. It stops on any failure and does not retry. Always use a new output
directory; never overwrite an earlier receipt to obtain a preferred outcome.

The original recorded primary/supplement audit stages took about 278/166 s on
one Xeon core, plus about 9 s for plots; source hashing and preparation add time.
These are historical measured stage times, not a guarantee on another machine.
The v2 entry point selects the first CPU in the caller's allowed affinity set
on Linux; `--cpu N` may select another allowed CPU. On other platforms the default
does not set affinity. Every component path is resolved separately, including
read-only symlink aliases to verified cached results.

The older `run_fresh_final_analysis_v1.py` is retained as an operational
acceptance record. Its host-specific/private-receipt interface is not this public
entry point. Failed infrastructure attempts remain in the old release evidence.

## Rebuild the report

The sixth archive restores the immutable report source, figures' inputs and
full audited values under `expanded/report_inputs`. The v2 renderer in the code
checkout verifies this bundle and applies explicit textual revisions. It does
not regenerate scientific results or silently edit the original bundle.

For Linux, use a lawful local installation of Times New Roman and Courier New.
Set `FONT_DIR` to a directory containing `times.ttf`, `timesbd.ttf`, `timesi.ttf`,
`timesbi.ttf` and `cour.ttf` (the last is loaded by the historical layout engine;
v2 report text uses Times New Roman). Fonts are not redistributed in the ZIP.
The following example uses the conventional msttcorefonts directory; change that
single assignment if your installed fonts are elsewhere.

```bash
python3.10 -m venv .venv-report
source .venv-report/bin/activate
python -m pip install -r code/reproduction/report-v2/requirements-report.txt
CODE_SHA=$(git -C code rev-parse HEAD)
FONT_DIR=/usr/share/fonts/truetype/msttcorefonts
python code/reproduction/report-v2/build_report_v2.py --workspace expanded/report_inputs --code-commit "$CODE_SHA" --code-tag cs5491-final-v2 --font-directory "$FONT_DIR" --output rebuilt-report
```

Expected: `GroupG042_Final.pdf`, `final_report.docx`, `content_blocks.json`,
figures and `format_verification.json` in `rebuilt-report`. The PDF must have
four body pages plus one reference page, A4, 12-point Times New Roman and 2.5 cm
margins. The renderer checks page bounds and hash-bound full results. A changed
font/runtime may change PDF/figure bytes; it must not change scientific values.

To rebuild and check actual Word pagination on Windows (PowerShell), from the
same working directory:

```powershell
python -m pip install -r code/reproduction/report-v2/requirements-report.txt
python -m pip install pywin32
$codeSha = git -C code rev-parse HEAD
python code/reproduction/report-v2/build_report_v2.py --workspace expanded/report_inputs --code-commit $codeSha --code-tag cs5491-final-v2 --font-directory C:/Windows/Fonts --output rebuilt-report-windows
python code/reproduction/report-v2/verify_word.py --output rebuilt-report-windows
```

Word must be installed; this check starts a separate hidden instance. Its receipt
is distinct from PDF rendering. For direct comparison with published content:

```bash
git clone --depth 1 --branch cs5491-final-report-v2 https://github.com/mant000/AI-Project.git report-code
python code/reproduction/report-v2/compare_report.py --rebuilt rebuilt-report --published report-code/delivery/final-report-v2 --output evidence/report-comparison.json
```

The comparison checks all content blocks, PDF page text and DOCX document XML.
Font-dependent PNG byte equality is recorded separately and is not a universal
cross-machine claim. The delivered report was also visually inspected in both
Word and standalone PDF rendering.

## Historical results, new execution and costs

[Historical analysis commands](historical_results.md) cover labels, adaptation,
fragments and common-pool screening. [Historical training and new execution](final_reproduction.md)
give the larger model/toolchain setup and training/evaluation pipelines. Acquiring
28 checkpoints is different from retraining them: 15 were exactly replayed on
the same host/GPU using cached non-final labels; the remaining 13 and raw label
regeneration were not rerun.

The [cost closeout](../results/final-evaluation-v1/final_cost_closeout.json)
links historical labeling, training, generation, screening and final-evaluation
scopes. Search, service, loading and coordinator clocks overlap; do not sum
them indiscriminately. A trajectory observed at both 1 and 5 s is charged once.
Unknown costs remain unknown. New release/reproduction work has separate
receipts; wall time is not GPU-active time. All old hash-bound receipts remain
unchanged even when their stage-time `final_delivery_complete` flag was false.

The v1 [acceptance manifest](../results/final-delivery-acceptance-v1/FINAL_DELIVERY_MANIFEST.json)
is the completed historical release. The v2 report's release identity and the
matching code ZIP checksum are supplied with the new deliverables; tags are
never moved to overwrite earlier submissions.
