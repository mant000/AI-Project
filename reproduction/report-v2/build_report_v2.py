"""Build the revised four-page report from the immutable public report-input bundle.

Only exposition changes: methods, primary estimates, seeds and failure policies
remain the original frozen study. Inputs are checked before and after rendering.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_text(pages, prefix, replacement):
    """Require one identified paragraph; avoid brittle positional edits."""
    matches = [block for page in pages for block in page if block.get('text', '').startswith(prefix)]
    if len(matches) != 1:
        raise ValueError('Expected exactly one original paragraph: ' + prefix)
    matches[0]['text'] = replacement


def revise(pages, original_summary):
    """Clarify the milestone closure and method without choosing new results."""
    replace_text(pages, 'Can search-state feedback',
        'Can search-state feedback improve LLM-generated TSP heuristics beyond complete-tour feedback? '
        'Following heuristic discovery [2], I generate edge-priority rules for guided local search (GLS) [1]. '
        'Sparse action values motivated generator adaptation and rule fragments, then common-pool screening. '
        'This completes the milestone\'s screening, independent final evaluation and reproduction plan; '
        'the conditional critic gate was not met. Each stage has separate data and protocols.')
    replace_text(pages, 'Action labels from',
        'Labels from 1,024 saved states on 256 training instances were about 97% zero. '
        'A three-seed graph Transformer achieved only 0.003910 percentage points (pp) of validation action benefit. '
        'Endpoint, predicted-action and measured-action discovery showed no state-feedback advantage; '
        'all 96 measured-action prompts gave tied parent/child values.')
    replace_text(pages, 'Execution-checked improvements',
        'Execution-checked improvements supported two-epoch QLoRA supervised fine-tuning (SFT), '
        'then terminal- or state-reward GRPO. SFT improved development quality; the state/B versus terminal/A '
        'GRPO contrast remained inconclusive (Table 1).')
    replace_text(pages, 'Table 1. Original-instance',
        'Table 1. Intervals condition on frozen programs, one shared SFT initialization and three GRPO seeds; '
        'they do not cover independent SFT retraining.')
    replace_text(pages, 'Rules replace only',
        'Rules replace the edge-penalty priority in best-improvement 2-opt GLS. The native rule is d/(1+p), '
        'where d is edge distance and p its penalty count. Bounded arithmetic expressions use at most 96 '
        'abstract-syntax-tree nodes and need no neural inference. A run has 200 sweep equivalents, or '
        '200n(n−3)/2 delta evaluations. Gap = 100(L/Lref−1), repriced on original distances. '
        'Reference tours need not be continuous optima; negative gaps remain.')
    replace_text(pages, 'CPU timing search wall/CPU:',
        'GPU work used one RTX3090 24GB. CPU timing search wall/CPU totals were '
        '72415.9/72356.8 s, counted once per trajectory. Public ledgers separate loading, coordination, '
        'historical training and unknown interruptions; these are not project-total GPU hours.')
    replace_text(pages, 'Public fixed source and owned-model retrieval',
        'Fixed public assets were anonymously retrieved; fresh-directory full analyses and report rebuilding '
        'passed. Fifteen of 28 owned models were exactly retrained using cached non-final labels on the same '
        'host/GPU; 13 models and label regeneration were not rerun. Source-file hashes and an isolated '
        'userspace LKH build also passed. New directories do not imply a new-machine full-training replication.')
    replace_text(pages, 'Endpoint screening (E) evaluates',
        'Endpoint screening (E) evaluates pool rules by complete-tour gap. For F, standard GLS supplies the '
        'first penalty state at or after half the work budget. A candidate controls 25% of remaining work, '
        'then standard GLS finishes. Mean final gap across affordable screening instances ranks rules; '
        'the best four undergo endpoint screening. Fragment ranking uses at most half the CPU cap. '
        'Four order seeds and four caps replay measured solver-service CPU, charging bank construction '
        'to F despite physical caching. The primary cap is 174.847 s; equal caps need not mean equal expenditure. '
        'Random selection is a zero-screening reference.')
    replace_text(pages, '6. Independent final evaluation', '6. Independent final evaluation')
    native = original_summary['physical_methods']['native_gls']['groups']['all']
    assert native['original_instances'] == 1194 and native['routes'] == 5970 and native['failed_routes'] == 0
    replace_text(pages, 'Table 5. Original counts',
        f"Table 5. Original counts in parentheses; subgroups are descriptive. Under the same 200-sweep cap, "
        f"native GLS averaged {native['mean_gap_percent']:.4f}% (descriptive baseline). Random retains five NN fallbacks.")
    replace_text(pages, 'All 137,310 physical runs',
        'All 137,310 physical runs were audited. On a280, five random-selection-3101 seed runs failed '
        'by division by zero; their marked NN fallbacks remain in the random control. E/F had no failures. '
        'E selected one unique program across four repetitions; F selected two, retaining all repetition weights.')
    replace_text(pages, 'Conditional on this frozen pool',
        'For this frozen pool and its selections, F yielded a slightly higher final gap than E. '
        'Denser conditional feedback did not establish a discovery or screening advantage. This does not '
        'show that state feedback is generally ineffective: one pool does not measure variability across '
        'independent generation runs. Gaps across development and final protocols cannot be directly ranked.')
    replace_text(pages, 'Both full audits passed:',
        'The full audits cover 137,310 primary and 57,000 supplement records. CPU timing keeps 30 failed '
        'deadline rows from 15 trajectories on a280, bier127 and pr76; all have last snapshots, with no '
        'NN replacement or retry and zero unavailable CPU rows. Neural timing has no failed/missing rows; maximum 1/5-s atomic overruns '
        'are 0.0454/0.0339 s. Late updates are excluded.')
    replace_text(pages, 'Timing is descriptive. Reference budgets differ;',
        'NeuralDirect averages three frozen action-value Transformers: mean predicted gains must exceed both 0.001 pp '
        'and ensemble standard deviation; otherwise native GLS is used. Timing is descriptive and '
        'reference budgets differ; LEHD continuous search is repriced on TSPLIB integers.')
    # The course specifies Times New Roman for all text, including the repository URL.
    for page in pages:
        for block in page:
            if block['kind'] == 'code':
                block['kind'] = 'p'
                block['text'] = 'Code: ' + block['text']
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True, help='Restored report_inputs directory')
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--code-tag', default='cs5491-final-v2')
    parser.add_argument('--font-directory', type=Path, required=True, help='Licensed TNR TTF directory')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    manifest_path = workspace / '_bundle/manifest.json'
    manifest = read(manifest_path)
    def verify():
        for name, record in manifest['files'].items():
            if sha(workspace / name) != record['sha256']:
                raise ValueError('Immutable report input changed: ' + name)
    verify()
    native_source = workspace / 'report_authoring/final/inputs/final-primary-v1/final-analysis__summary.json'
    summary = read(native_source)
    module_dir = workspace / 'report_authoring/final'
    sys.path.insert(0, str(module_dir))
    spec = importlib.util.spec_from_file_location('immutable_report_v1', module_dir / 'build_final_release_report.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    old_content = original.release_content
    original.release_content = lambda *a, **kw: revise(old_content(*a, **kw), summary)
    sys.argv = [str(module_dir / 'build_final_release_report.py'),
                '--values-directory', str(module_dir / 'inputs/full-supplements-v1'),
                '--code-commit', args.code_commit, '--code-tag', args.code_tag,
                '--font-directory', str(args.font_directory.resolve()), '--output', str(args.output.resolve())]
    original.main()
    verify()
    proof_path = args.output / 'format_verification.json'
    proof = read(proof_path)
    proof.update(editorial_revision='v2', editorial_source_sha256=sha(__file__),
                 immutable_input_bundle_manifest_sha256=sha(manifest_path),
                 native_GLS_source_sha256=sha(native_source),
                 new_experiments_or_method_changes=False,
                 milestone_alignment_document='docs/milestone_to_final.md')
    proof_path.write_text(json.dumps(proof, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
