Audited CS5491 final evaluation data; final delivery/report acceptance is separate.
Pin this checkout by its published immutable Git commit.
python assemble_final_outputs_v1.py --checkout . --output ../assembled --extract-to ../expanded
python <code-checkout>/reproduction/final-publication-v1/export_full_final_values.py --primary-root ../expanded/exact_and_primary --supplement-root ../expanded/cpu_timing_full_audits_figures --output ../exported
python ../expanded/report_inputs/report_authoring/final/build_final_release_report.py --values-directory ../expanded/report_inputs/report_authoring/final/inputs/full-supplements-v1 --code-tag <fixed-code-tag> --code-commit <resolved-40-character-code-SHA> --font-directory <licensed-Times-New-Roman-directory> --output ../rebuilt-final-report
All methods/aliases/five seeds/failures/missing rows are retained. Sources and analysis froze before final access.
No new solver, training or selection is performed by the assembler/exporter.
