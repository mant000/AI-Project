# Reproduce the report and code package

The deliverables are the English report and the code package at
`cs5491-final-v3`. Report binaries use `cs5491-final-report-v3`. Scientific methods,
seeds, arithmetic and saved outcomes remain the original frozen study. This guide
works with a cloned source tree or an extracted ZIP; a `.git` directory in `code/`
is never required.

The [source inventory](../SOURCE_INVENTORY.json) records fixed asset identities,
required downloads and the complete historical tree. Earlier v2 acceptance files
are dated evidence for that release; they do not certify the v3 package.

## Restore results and export tables

Use Python 3.10. Start in a new directory with `code/` containing the extracted
ZIP, or clone `cs5491-final-v3` into it. Run these Linux-shell commands from its
parent directory:

```bash
set -euo pipefail
git clone --depth 1 --branch final-evaluation-assets-2026-12-03-v1 https://github.com/mant000/AI-Project.git assets
git -C assets fetch --depth 1 origin 6e924592286f97a0f2705f1e85bde60d335b8f8c
git -C assets checkout --detach 6e924592286f97a0f2705f1e85bde60d335b8f8c
python3.10 -c "import hashlib,pathlib; assert hashlib.sha256(pathlib.Path('assets/final_outputs_manifest.json').read_bytes()).hexdigest() == '35c969d69778a81273c70fe4efd0917ac586af713fc0154d9f5902de2ec130c9'"
python3.10 code/reproduction/final-publication-v1/assemble_final_outputs_v1.py --checkout assets --output assembled --extract-to expanded
python3.10 code/reproduction/reproduce_saved_results.py --mode tables --expanded expanded --output verified-tables
```

The assembler verifies every archive part and assembled archive before extraction.
The six archives are about 108 MB; allow several GB and 30,000 free inodes for
restored results and new analyses. The table workflow needs only Python's standard
library, verifies the original full analyses and all 21 frozen source files, and
exports complete physical/logical-alias tables, source/size summaries, timing
counts and cost evidence. It needs neither model weights nor official source data.
`verified-tables/completed.json` must report `passed_saved_result_tables`.

A cached local v3 staging export took 2.959 s after initial input/hash checks;
this excludes acquisition and extraction. It is not a runtime guarantee.
Use new output directories throughout. Failed receipts remain separate;
these helpers stop instead of automatically retrying an analysis.

## Independently audit saved routes

This operation rebuilds the 1,194-original input panel, reprices all 137,310 primary
and 57,000 supplementary records, compares original scientific/failure/cost fields
and per-route bytes, and rebuilds plots. It runs no new solver trajectory or training.

Install the CPU environment; Torch, model checkpoints and an LKH executable are
not needed for saved-route analysis. The full scientific tests target Linux or
WSL because the original scripts use `resource`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements-cpu.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CODE_ROOT="$PWD/code"
RUNTIME_ROOT="$PWD/runtime"
INPUT_TOOL="$CODE_ROOT/reproduction/final-inputs-v1/fetch_final_sources.py"
FREEZE="$CODE_ROOT/results/final-method-freeze-v1/protocol_frozen.json"
mkdir -p "$RUNTIME_ROOT" evidence
python "$INPUT_TOOL" plan --code "$CODE_ROOT" --freeze "$FREEZE" --root "$RUNTIME_ROOT" --output evidence/source-plan.json
python "$INPUT_TOOL" fetch --execute --code "$CODE_ROOT" --freeze "$FREEZE" --root "$RUNTIME_ROOT" --output evidence/source-fetch-01.json
python "$INPUT_TOOL" verify --code "$CODE_ROOT" --freeze "$FREEZE" --root "$RUNTIME_ROOT" --output evidence/six-source-verification.json
python code/reproduction/reproduce_saved_results.py --mode audit --expanded expanded --runtime "$RUNTIME_ROOT" --output verified-audit
```

The six original files must match their frozen hashes. The official Joshi carrier
is a 5.84 GB compressed download; its optional 8.94 GB training member is not
needed here. For importing already downloaded official bytes, see
[source acquisition](final_source_acquisition.md). Import verification proves
byte identity, not a fresh network download.

Expected: source verification reports `all_selected_frozen_inputs_verified`, and
`verified-audit/completed.json` reports `passed_saved_result_audit`. The helper
selects the first allowed Linux CPU, or accepts `--cpu N` within the caller's
affinity set. Other platforms omit affinity by default. Each component path is
resolved separately, including read-only aliases to verified caches. No private
collector receipt or original operator path is required.

Allow roughly eight minutes on one Xeon core for the cached-input audit and
plots (the same entry point measured 460.3 s in the v2 release), plus download
and input hashing time.

## Rebuild the report

The sixth archive restores `expanded/report_inputs`: the immutable report
builder, figures' inputs and full audited values. The v3 wrapper verifies this
bundle and applies presentation changes without changing scientific inputs.

Install report dependencies and provide licensed Times New Roman fonts. The
historical layout engine also loads Courier New: `FONT_DIR` needs `times.ttf`,
`timesbd.ttf`, `timesi.ttf`, `timesbi.ttf` and `cour.ttf`. Fonts are not redistributed.

The source SHA comes from the public annotated release tag, so this also works
from the ZIP. The `^{}` suffix resolves the tag to its commit, not its tag object.
Do not use the current working directory's Git HEAD.

```bash
python3.10 -m venv .venv-report
source .venv-report/bin/activate
python -m pip install -r code/reproduction/report-v3/requirements-report.txt
CODE_SHA=$(git ls-remote https://github.com/mant000/AI-Project.git 'refs/tags/cs5491-final-v3^{}' | cut -f1)
test ${#CODE_SHA} -eq 40
FONT_DIR=/usr/share/fonts/truetype/msttcorefonts
python code/reproduction/report-v3/build_report_v3.py --workspace expanded/report_inputs --code-commit "$CODE_SHA" --code-tag cs5491-final-v3 --font-directory "$FONT_DIR" --output rebuilt-report
```

Expected: PDF, DOCX, content blocks, figures and `format_verification.json`.
The report has four body pages plus references, A4, 12-point Times New Roman,
single spacing and 2.5 cm margins. Hashes and page bounds are checked; changed
fonts or runtimes may change container/figure bytes without changing results.
The v3 preview rendered in 3.7 s on the Windows review host; Word export and
visual inspection are separate steps.

For actual Word pagination on Windows, Word must be installed. From the same
parent directory, using PowerShell:

```powershell
python -m pip install -r code/reproduction/report-v3/requirements-report.txt
python -m pip install pywin32
$codeSha = ((git ls-remote https://github.com/mant000/AI-Project.git 'refs/tags/cs5491-final-v3^{}') -split '\s+')[0]
if ($codeSha.Length -ne 40) { throw 'The public release tag did not resolve' }
python code/reproduction/report-v3/build_report_v3.py --workspace expanded/report_inputs --code-commit $codeSha --code-tag cs5491-final-v3 --font-directory C:/Windows/Fonts --output rebuilt-report-windows
python code/reproduction/report-v3/verify_word.py --output rebuilt-report-windows
```

The Word check starts a separate hidden instance and produces its own receipt.
For comparison with the published report, retrieve its tag separately:

```bash
git clone --depth 1 --branch cs5491-final-report-v3 https://github.com/mant000/AI-Project.git report-code
python code/reproduction/report-v3/compare_report.py --rebuilt rebuilt-report --published report-code/delivery/final-report-v3 --output evidence/report-comparison.json
```

Comparison checks exact content blocks and DOCX body XML, five PDF page texts
after whitespace normalization, and a nonempty matching figure inventory. PNG
equality is reported separately; changed PNGs require visual review. This check
does not replace page-by-page visual inspection.

## Tests

After installing `requirements-cpu.txt`, from the parent directory:

```bash
(cd code && python -B -m unittest discover -s tests)
(cd code && python -B -m unittest discover -s tests_delivery)
(cd code && python -B -m unittest discover -s reproduction/final-inputs-v1 -p 'test_*.py')
(cd code && python -B -m unittest discover -s reproduction/final-publication-v1 -p 'test_*.py')
```

These groups contain 77 scientific, 6 delivery, 9 acquisition and 3 exporter tests.
Report-comparison gate tests use a stub and need no report dependencies. Retired
private-collector and cost-publication tests remain in the fixed historical tree
with their helpers; they are not counted here. Synthetic tests do not replace
the complete saved-route audit.

## Historical work and costs

[Historical results](historical_results.md) gives complete-tree restoration and
commands for labels, adaptations, feedback mechanisms and screening. Table 1 and
Figure 1 are rebuilt there; Tables 2/4/5 use the current saved-route entry;
Table 3/Figure 2 use screening analysis. The report-input bundle supplies the
checked values and presentation for all five tables and two figures.

[Training reproduction](final_reproduction.md) retains source/model acquisition
and optional training/new-solver recipes. All 28 owned models can be retrieved;
15 were exactly replayed using cached non-final labels on the same host/GPU.
The other 13 and raw-label regeneration were not rerun.

The [cost closeout](../results/final-evaluation-v1/final_cost_closeout.json) retains
historical and final scopes, unknown interruptions and nested clocks. Do not add
search/service/loading/coordinator clocks indiscriminately, or charge a trajectory
twice for its two timing deadlines. Unknown work is not zero; wall time is not
GPU-active time. Negative results, failures, archives and old reports remain at
immutable public commits.
