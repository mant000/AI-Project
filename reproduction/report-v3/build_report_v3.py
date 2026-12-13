"""Render a narrative revision from the immutable, audited report input bundle.

No experiments are run. The five numerical tables and two scientific figures
come from the original renderer; only exposition and page allocation change.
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


def revise(pages, summary, values, tag):
    """Preserve numerical exhibits and explain the existing research sequence."""
    p = lambda text: dict(kind='p', text=text)
    h = lambda text: dict(kind='h', text=text)
    tables = [b for page in pages for b in page if b['kind'] == 'table']
    figures = [b for page in pages for b in page if b['kind'] == 'figure']
    assert len(tables) == 5 and [b['name'] for b in figures] == ['mechanism', 'screening_effects']
    primary_ci = next(b for page in pages for b in page
                      if b.get('text', '').startswith('The predeclared F-E contrast'))
    native = summary['physical_methods']['native_gls']['groups']['all']
    assert (native['original_instances'], native['routes'], native['failed_routes']) == (1194, 5970, 0)
    selected = {}
    for method in values['physical_methods']:
        for alias in method.get('aliases', []):
            if alias.get('study') == 'common_pool' and alias.get('arm') in ('E', 'F') and alias.get('budget_multiplier') == 4:
                selected[(alias['arm'], alias['screening_seed'])] = method['expression']
    assert [selected[('E', seed)] for seed in (3101, 3102, 3103, 3104)] == ['d / (1 + 0.25 * p)'] * 4
    assert [selected[('F', seed)] for seed in (3101, 3102, 3103, 3104)] == [
        'd / (1 + p) ** 0.5', 'd / (1 + sqrt(p))', 'd / (1 + p) ** 0.5', 'd / (1 + sqrt(p))']
    revised = [[
        pages[0][0], pages[0][1], pages[0][2],
        p('Code: https://github.com/mant000/AI-Project | ' + tag),
        h('1. Problem and research question'),
        p('The Euclidean traveling salesman problem (TSP) asks for a shortest tour visiting every city once. '
          'LLM-assisted heuristic design [2] searches for executable rules using tour quality as feedback. '
          'A completed tour, however, says little about which intermediate decisions helped. I investigate '
          'whether feedback from search states can guide this search. The project tests three linked '
          'questions: whether action values carry a useful signal, whether longer rule interventions enrich '
          'it, and whether that information selects better rules.'),
        h('2. Solver and early experiments'),
        p('Guided local search (GLS) [1] alternates best-improvement 2-opt with edge penalties to escape '
          'local optima. A candidate rule chooses the edge to penalize; native GLS uses d/(1+p), where d '
          'is distance and p the penalty count. Rules are arithmetic expressions of at most 96 '
          'abstract-syntax-tree nodes and run without neural inference. Final fixed-work evaluation allows 200 sweep '
          'equivalents, or 200n(n−3)/2 delta evaluations. Gap = 100(L/Lref−1), using original distances. '
          'Reference tours are not necessarily continuous optima, so negative gaps are retained.'),
        p('Initial action labels from 1,024 saved states on 256 training instances were about 97% zero. '
          'A three-seed graph Transformer gave only 0.003910 percentage points (pp) of validation action '
          'benefit; all 96 measured-action prompts tied parent and child. In a separate generator-adaptation '
          'experiment, execution-checked improvements supported two-epoch QLoRA supervised fine-tuning '
          '(SFT), followed by terminal- or state-reward GRPO. SFT improved development quality, but '
          'state/B versus terminal/A GRPO remained inconclusive (Table 1).'),
        tables[0],
        p('Table 1. Intervals condition on frozen programs, one shared SFT initialization and three GRPO '
          'seeds; independent SFT retraining is not represented.'),
        tables[1],
        p('Table 2. Reference gaps on 1,194 originals × five seeds, with zero failures. Budgets differ: '
          'LKH 1,000 trials [6], LEHD greedy/RRC10 [5], and NeuralDirect 200 sweeps plus GPU.'),
        p('NeuralDirect uses mean predicted gains from three frozen Transformers above both 0.001 pp '
          'and ensemble standard deviation; otherwise it uses native GLS. LEHD tours are repriced on TSPLIB integers.'),
    ], [
        h('3. From action values to rule fragments'),
        p('A rule acts repeatedly during search, whereas one penalty action may leave the final tour '
          'unchanged. I therefore tested longer interventions from identical saved states and random-number '
          'seeds. Single applies a candidate once; Fragment applies it for 25% of remaining delta work, '
          'then returns to standard GLS; Persistent applies it throughout. All branches finish at the same '
          'work cap. Persistent is a conditional diagnostic target, never discovery feedback.'),
        figures[0],
        p('Nonzero outcomes rose from 0.53% to 10.01%, a paired-original increase of 9.48 pp [7.79, 11.26]. '
          'Tie-aware agreement rose from 0.504 to 0.573; all 56,832 branch tours repriced exactly. '
          'Fragments expose more differences between rules at a given state. Whether those differences '
          'help discover a better rule is a separate empirical question.'),
        p('The subsequent 384-output study compared endpoint feedback (A), one-penalty feedback (P) and '
          'fragments (F) with four matched discovery seeds. On 64 independent development originals, '
          'F−A was -0.0697 pp [-0.1739, +0.0000]. The crossed interval touched zero and missed the '
          'predeclared success gate. Denser feedback had not translated into a stable discovery advantage.'),
        h('4. Separating generation from selection'),
        p('The final study holds the candidate pool fixed so both screening methods face the same choices. '
          'A frozen base Qwen2.5-Coder-7B-Instruct [4], without the earlier SFT/GRPO adapters, produced '
          '256 proposals (four seeds × 64), including 124 valid expressions. Twelve manual rules precede '
          'them. Source and complete route-vector deduplication on 16 probe originals retained the first '
          '37 distinct behaviors, below the cap of 64. Pool membership used no quality ranking.'),
        p('Probe, screening and evaluation sets contain 16, 64 and 64 fresh originals, balanced between '
          'TSP50/100 and checked against earlier identities and exact/float32 coordinates. Invalid proposals '
          'and duplicates still consume generation budget. The pool freezes before screening; selections '
          'freeze before held-out evaluation. This isolates screening utility within a mixed manual/LLM pool.'),
    ], [
        h('5. Does fragment screening select better rules?'),
        p('Endpoint screening (E) ranks rules by complete-tour gap. Fragment screening (F) starts from '
          'the first native-GLS penalty state at or after half the work budget. Each candidate controls '
          '25% of remaining work, then standard GLS finishes. Mean final gap across affordable screening '
          'instances ranks candidates; the best four receive endpoint screening. Fragment ranking uses '
          'at most half the CPU cap. Four order seeds and four caps replay measured solver-service CPU, '
          'charging state-bank construction to F despite caching. The primary cap is 174.847 s; random '
          'selection spends no screening CPU.'),
        tables[2],
        p('Table 3. Five solver seeds per held-out original, with all four screening repetitions retained. '
          'Regret is relative to the held-out pool-best rule, a diagnostic oracle.'),
        figures[1],
        p('At the primary cap, F−E=+0.0484 pp [-0.0265, +0.1224]. The size effects disagree: TSP50 '
          '-0.0286 and TSP100 +0.1254 pp. A new critic was conditional on an upper 95% limit below '
          'zero and benefit on both sizes. Neither requirement was met, so the final method retains '
          'measured feedback without training a critic.'),
        p('The common cap controls the allowance, while actual charges differ: E uses 165.00 s and F '
          '102.58 s. The experiment therefore compares these screening policies under the same cap; '
          'it does not establish an advantage at equal actual expenditure. Generation and common I/O '
          'are outside this cap.'),
        tables[3],
        p('Table 4. Gap (%) [complete originals/138]; four E/F/random selections × five seeds, with no '
          'imputation. Neural additionally uses a GPU. All 23 CPU methods remain in the public results.'),
        p('Timing gives complementary context: E is slightly better than native GLS at 1 s, whereas '
          'native GLS is better at 5 s. Selection under a fixed work cap does not guarantee the best '
          'tour at every time limit.'),
    ], [
        h('6. Independent final evaluation'),
        p('Methods and analysis froze before evaluating 1,194 originals from Joshi TSP50/100/200 [3], '
          'INViT TSP100 [7] and EUC_2D TSPLIB [8]. Table 5 averages five solver seeds and four frozen '
          'selections at 200 sweeps, retaining repeated-selection weights when programs coincide.'),
        tables[4],
        p(f"Table 5. Counts are originals; subgroups are descriptive. Native GLS averaged {native['mean_gap_percent']:.4f}% "
          'under the same cap. The random control retains five nearest-neighbor (NN) fallbacks.'),
        primary_ci,
        p('E selected d/(1+0.25p) in all four repetitions. F selected d/sqrt(1+p) and d/(1+sqrt(p)) '
          'twice each. All three belong to the manual part of the shared pool.'),
        p('Five random-selection-3101 seeds on a280 failed by division by zero and retained their marked '
          'NN fallbacks; E/F had no failures. CPU timing retains 30 failed deadline rows from 15 '
          'trajectories on a280, bier127 and pr76. '
          'All have last snapshots, no NN replacement or retry, and zero unavailable CPU rows.'),
        p('Neural timing has no failed/missing rows; deadline records exclude late updates. GPU work '
          'used one RTX3090 24GB. CPU timing alone used 20.1 core-hours; detailed cost and reproduction '
          'scopes accompany the public code.'),
        h('7. Interpretation'),
        p('Both screened arms have lower average gaps than random selection and native GLS under the '
          '200-sweep cap. Endpoint screening nevertheless selected slightly better final rules: F has a '
          'higher gap in eight of nine descriptive strata and overall. Together, Figure 1 and Table 5 '
          'show why feedback sensitivity and selection quality need separate evaluation. Longer '
          'interventions reveal more differences at saved states, but did not establish a reliable '
          'discovery or screening advantage in the tested protocols.'),
        p('This conclusion is conditional on one frozen pool; independently repeated generation remains '
          'unmeasured. Earlier stages use separate data and budgets, so their gaps cannot be ranked '
          'as one cross-stage experiment.'),
    ], pages[4]]
    # Reference-page publication bookkeeping is replaced by a concise locator.
    revised[4] = [dict(b) for b in revised[4]]
    revised[4][-2]['text'] = 'Software versions: LKH 3.0.6 (mirror revision 9a51de3), INViT release f11a602, and TSPLIB95. Source manifests pin these inputs.'
    release = next(b['text'] for b in pages[4] if b.get('text', '').startswith('Code/reproduction release:'))
    revised[4][-1]['text'] = release.split('. Public data')[0].replace('Code/reproduction release:', 'Code:') + '.'
    assert [b['rows'] for page in revised for b in page if b['kind'] == 'table'] == [b['rows'] for b in tables]
    return revised


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--code-tag', default='cs5491-final-v3')
    parser.add_argument('--font-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    manifest_path = workspace / '_bundle/manifest.json'
    manifest = read(manifest_path)
    def verify():
        for name, record in manifest['files'].items():
            if sha(workspace / name) != record['sha256']:
                raise ValueError('Immutable report input changed: ' + name)
    verify()
    module_dir = workspace / 'report_authoring/final'
    native_source = module_dir / 'inputs/final-primary-v1/final-analysis__summary.json'
    values_source = module_dir / 'inputs/full-supplements-v1/full_values.json'
    summary, values = read(native_source), read(values_source)
    sys.path.insert(0, str(module_dir))
    spec = importlib.util.spec_from_file_location('immutable_report_v1', module_dir / 'build_final_release_report.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    old_content = original.release_content
    original.release_content = lambda *a, **kw: revise(old_content(*a, **kw), summary, values, args.code_tag)
    sys.argv = [str(module_dir / 'build_final_release_report.py'),
                '--values-directory', str(module_dir / 'inputs/full-supplements-v1'),
                '--code-commit', args.code_commit, '--code-tag', args.code_tag,
                '--font-directory', str(args.font_directory.resolve()), '--output', str(args.output.resolve())]
    original.main()
    verify()
    proof_path = args.output / 'format_verification.json'
    proof = read(proof_path)
    proof.update(editorial_revision='v3', editorial_source_sha256=sha(__file__),
                 immutable_input_bundle_manifest_sha256=sha(manifest_path),
                 native_GLS_source_sha256=sha(native_source), selected_rules_source_sha256=sha(values_source),
                 new_experiments_or_method_changes=False, five_original_numerical_tables_preserved=True,
                 primary_conditional_and_crossed_intervals_preserved=True)
    proof_path.write_text(json.dumps(proof, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
