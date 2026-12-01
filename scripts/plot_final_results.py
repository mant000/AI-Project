"""Plot audited final-stage summaries without selecting methods or fitting data.

Screening curves use all frozen budget points. Optional final figures use the
audited primary F-E comparison and report source-group intervals separately.
The font defaults to portable DejaVu Serif; supply Times New Roman for the report.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(fig, output, name):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(output / f'{name}.{ext}', dpi=250)
    plt.close(fig)


def screening_figure(summary, output):
    """Show all budget points and crossed uncertainty, including negative results."""
    if summary.get('status') != 'passed' or summary.get('final_opened') is not False:
        raise ValueError('Expected an audited screening summary, not a final result')
    rows = sorted(summary['budgets'], key=lambda row: row['budget_multiplier'])
    x = [row['budget_multiplier'] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), layout='constrained')
    for arm, label, color in [('E', 'Endpoint', '#315f85'), ('F', 'Fragment', '#167767'),
                               ('random', 'Random', '#969696')]:
        y = [row['arms'][arm]['mean_gap_percent'] for row in rows]
        axes[0].plot(x, y, 'o-', label=label, color=color, markersize=4)
    axes[0].axhline(summary['oracle']['mean_gap_percent'], linestyle=':', color='#555555',
                   label='Pool oracle')
    axes[0].set_ylabel('Held-out gap (%)')
    axes[0].legend(fontsize=9, frameon=False)
    contrasts = [row['contrasts']['F-E'] for row in rows]
    mean = np.asarray([row['mean_gap_pp'] for row in contrasts])
    low = np.asarray([row['ci95_low'] for row in contrasts])
    high = np.asarray([row['ci95_high'] for row in contrasts])
    axes[1].errorbar(x, mean, yerr=np.maximum(0, [mean-low, high-mean]), fmt='o-',
                     color='#167767', capsize=4, markersize=4)
    axes[1].axhline(0, color='#777777', linewidth=.8)
    axes[1].set_ylabel('F − E gap (pp)')
    for ax in axes:
        ax.set_xscale('log', base=2)
        ax.set_xticks(x, [str(v).removesuffix('.0') for v in x])
        ax.set_xlabel('CPU budget multiplier')
    save(fig, output, 'screening_budget')


def final_figure(summary, output):
    """Use predeclared primary intervals and display every source group."""
    if summary.get('status') != 'passed' or summary.get('no_selection_from_final') is not True:
        raise ValueError('Expected an independently audited final summary')
    names = [name for name in summary['contrasts'] if name == 'all' or name.startswith('group/')]
    if len(names) < 2:
        raise ValueError('Final summary does not contain source-group contrasts')
    rows = [summary['contrasts'][name]['primary_original_instance_interval'] for name in names]
    mean = np.asarray([row['mean_gap_pp'] for row in rows])
    low = np.asarray([row['ci95_low'] for row in rows])
    high = np.asarray([row['ci95_high'] for row in rows])
    fig, ax = plt.subplots(figsize=(6.3, max(2.5, .32*len(names))), layout='constrained')
    ax.errorbar(mean, np.arange(len(names)), xerr=np.maximum(0, [mean-low, high-mean]),
                fmt='o', color='#167767', capsize=4, markersize=4)
    ax.axvline(0, color='#777777', linewidth=.8)
    ax.set_yticks(np.arange(len(names)), [name.removeprefix('group/') for name in names])
    ax.invert_yaxis()
    ax.set_xlabel('Fragment − endpoint final gap (pp; lower is better)')
    save(fig, output, 'final_source_contrasts')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screening', type=Path, required=True, help='Audited screening summary.json')
    parser.add_argument('--final-analysis', type=Path, help='Audited final analysis directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--font-directory', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    font = 'DejaVu Serif'
    if args.font_directory:
        for name in ('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf'):
            font_manager.fontManager.addfont(str(args.font_directory / name))
        font = font_manager.FontProperties(fname=args.font_directory / 'times.ttf').get_name()
        if font != 'Times New Roman':
            raise ValueError('Report font must be Times New Roman')
    plt.rcParams.update({'font.family': font, 'font.size': 12, 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False})
    screening_figure(read(args.screening), args.output)
    sources = {str(args.screening): digest(args.screening)}
    if args.final_analysis:
        proof = read(args.final_analysis / 'verification.json')
        if proof.get('status') != 'passed':
            raise ValueError('Final analysis verification failed')
        for name, expected in proof['output_sha256'].items():
            if digest(args.final_analysis / name) != expected:
                raise ValueError('Audited final analysis output changed: ' + name)
        path = args.final_analysis / 'summary.json'
        final_figure(read(path), args.output)
        sources[str(path)] = digest(path)
        sources[str(args.final_analysis / 'verification.json')] = digest(args.final_analysis / 'verification.json')
    files = [p for p in args.output.iterdir() if p.suffix in {'.png', '.pdf', '.svg'}]
    (args.output / 'figure_provenance.json').write_text(json.dumps(dict(
        source_sha256=digest(Path(__file__)), input_sha256=sources, font=font,
        output_sha256={p.name: digest(p) for p in files},
        screening_interval='Crossed screening seeds and size-stratified originals; conditional on one generated pool',
        final_interval='Source-stratified originals conditional on all frozen selections',
        oracle='Nondeployable single pool-wide rule chosen on independent screening evaluation outcomes',
        no_methods_selected_by_plotting=True), indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
