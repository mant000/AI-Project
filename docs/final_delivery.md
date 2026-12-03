# Final scientific evaluation and reproduction

Both original frozen analyses passed: 137,310 primary and 57,000 supplementary
records. Every frozen method, historical/manual/common-pool alias, five solver
seeds, numerical failure and unavailable observation is retained. Timing is
descriptive; it does not replace the primary F-minus-E test. Reference budgets
and GPU-assisted NeuralDirect use different resources. The critic-training
gate failed on utility evidence, not a GPU-hour cap.

The immutable execution source is b8fd36b50f57ce8cff2da6b25f953a6f0cb73530.
The final delivery code tag is `cs5491-final-v1`; resolve it with
`git rev-parse cs5491-final-v1^{commit}` after fetching tags. Report binaries
are published separately at `cs5491-final-report-v1` and embed the code revision.
This avoids a PDF/commit self-reference. Report binary acceptance is separate.

## Obtain the exact data and reproduce tables

```bash
git clone --depth 1 --branch cs5491-final-v1 https://github.com/mant000/AI-Project.git code
git clone --depth 1 --branch final-evaluation-assets-2026-12-03-v1 https://github.com/mant000/AI-Project.git assets
git -C assets fetch --depth 1 origin 6e924592286f97a0f2705f1e85bde60d335b8f8c
git -C assets checkout --detach 6e924592286f97a0f2705f1e85bde60d335b8f8c
python code/reproduction/final-publication-v1/assemble_final_outputs_v1.py --checkout assets --output assembled --extract-to expanded
python code/reproduction/final-publication-v1/export_full_final_values.py --primary-root expanded/exact_and_primary --supplement-root expanded/cpu_timing_full_audits_figures --output exported
```

Asset commit: `6e924592286f97a0f2705f1e85bde60d335b8f8c`; catalog SHA256:
`35c969d69778a81273c70fe4efd0917ac586af713fc0154d9f5902de2ec130c9`. The exporter verifies
both original full audit hashes and refuses a partial analysis. Its compact
E/F/random timing cells retain allfour selections including duplicate rules;
any missing seed makes an original incomplete. Conditional available-only
means and matched-complete-original F-E differences remain separately labeled.
All physical/logical/source/size tables are under `results/final-evaluation-v1`.

## Rebuild the input panel, original analyses and plots

Use the fixed source/model acquisition commands in [final_reproduction.md](final_reproduction.md)
and [final_source_acquisition.md](final_source_acquisition.md). Provide the six
verified official files in `runtime`. This is required for deterministic route
repricing; the public output archives do not replace source acquisition.

```bash
python code/scripts/prepare_final_inputs.py --root runtime --manifest code/configs/final_reserved_manifest.csv --freeze "$(realpath expanded/exact_and_primary/final-freeze-v1/protocol_frozen.json)" --output prepared
python code/scripts/analyze_final.py --prepared "$(realpath prepared)" --study "$(realpath expanded/exact_and_primary/final-exact)" --freeze "$(realpath expanded/exact_and_primary/final-freeze-v1/protocol_frozen.json)" --output rebuilt-primary
python code/scripts/analyze_final_supplements.py --prepared "$(realpath prepared)" --freeze "$(realpath expanded/exact_and_primary/final-freeze-v1/protocol_frozen.json)" --timing-freeze "$(realpath expanded/exact_and_primary/final-freeze-v1/timing_frozen.json)" --references "$(realpath expanded/references/final-references)" --neural-fixed-work "$(realpath expanded/neural_fixed/final-neural)" --cpu-timing "$(realpath expanded/cpu_timing_full_audits_figures/final-timing)" --neural-timing "$(realpath expanded/neural_timing/final-neural-timing)" --output rebuilt-supplements
python code/scripts/plot_final_results.py --screening code/results/common-pool-screening-v1/summary.json --final-analysis rebuilt-primary --output figures
```

These are deterministic audits of saved routes, not new solver trials. Fresh
analysis timestamps/analysis clocks may change; scientific/cost/coverage fields,
instance means and route metrics must agree. A separate acceptance helper is in
`reproduction/final-publication-v1/run_fresh_final_analysis_v1.py`. It requires
the original completed pipeline, both full audits and an anonymous code receipt.

## Rebuild the report and understand costs

The sixth result archive contains a relocatable report source/input workspace,
without raw Microsoft fonts. From `expanded/report_inputs`, run:

```bash
python report_authoring/final/build_final_release_report.py --values-directory report_authoring/final/inputs/full-supplements-v1 --code-tag cs5491-final-v1 --code-commit <resolved40-character-code-SHA> --font-directory <licensed-Times-New-Roman-directory> --output rebuilt-final
```

Install `report_authoring/requirements.txt` and matplotlib in an appropriate
Python environment. Actual editable Word pagination additionally requires Word
on Windows and pywin32. Raw OS fonts are not distributed. The report-source
bundle is fixed before the code SHA is passed to its renderer.

The historical30 scopes, completed delivery scopes, full physical search/
service/task/loading/coordinator evidence and explicit unmeasured clocks are
linked by the final cost closeout ledger. Do not add overlapping scopes, count
logical aliases as extra solves, or infer GPU-active hours from wall time.
Report/release work after code freeze is recorded in a separate activity addendum.
The15-model exact retraining proof uses the same host/GPU and cached non-final
labels; remaining13 models and raw label regeneration were not rerun.

Path note: pass absolute resolved study directories to the frozen audit CLIs, especially when cached inputs use symlink aliases. The initial same-host alias attempt failed before analysis output; its failure is retained in the report reproduction evidence. The continuation changed only input path spelling, reused the newly prepared panel and anonymous C source, and compared both complete scientific outputs byte-for-byte. No solver trajectory or frozen analysis code was changed.
