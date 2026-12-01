"""Generate the convergence matrix and observed matched-budget samples. BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path

from four_quadrant_cfr import GAMES
from quadrant_endurance import assert_matrix_passes
from quadrant_matrix import read_trace, summarize


GAME_LABEL = dict(zip(GAMES, ('MP', 'RPS', 'RPS*', 'KP3', 'KP13', 'Leduc'), strict=True))


def exact_cell(entry):
    if entry is None:
        return 'Pending'
    first = entry['first_gate']
    return f"Pass at {first['rounds']:,}" if first else f"Open at {entry['last']['rounds']:,}"


def neural_cell(matrix, section, game):
    values = []
    for seed in (0, 42):
        entry = matrix.get(f'{section}/{game}-{seed}')
        if entry is None or entry['worst_last_window'] is None:
            values.append('pending')
            continue
        scale = 1e3 if game == 'leduc' else 1e6
        score = entry['worst_last_window'] * scale
        state = '✓' if entry['latest_pass'] else 'lost' if entry['first_gate'] else 'open'
        values.append(f'{score:.3g} {state}')
    return ' / '.join(values)


def collect_budget_samples(root):
    result = {}
    for path in sorted(root.glob('*/*/trace.jsonl*')):
        rows = read_trace(path)
        key = str(path.parent.relative_to(root))
        fieldsets = ('rounds', (816, 2176, 2992, 10000)), ('seconds', (10, 30, 60, 120, 300))
        result[key] = {}
        for field, targets in fieldsets:
            result[key][field] = {}
            for value in targets:
                prior = [row for row in rows if row[field] <= value]
                result[key][field][str(value)] = prior[-1] if prior else None
    return result


def make_report(root):
    matrix = summarize(root)
    lines = ['# Four-quadrant convergence and stability', '',
             'Each neural cell lists the worst exploitability over the final 32 fits for seeds 0 / 42. '
             'Values use µ in the smaller games and mBB per hand in Leduc. '
             'The exact columns give the first round below 1 µ. ✓ denotes a sustained pass.',
             '', '| Game | Q1 exact | Q2 exact | Q3 sparse | Q4 sparse | Q3 joint | Q4 joint | Q3 sparse 512 | Q4 sparse 512 |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for game in GAMES:
        exact = [exact_cell(matrix.get(f'{section}/{game}')) for section in ('q1', 'q2')]
        neural = [neural_cell(matrix, section, game)
                  for section in ('q3', 'q4', 'q3-joint', 'q4-joint', 'q3-512', 'q4-512')]
        if game == 'leduc':
            neural[-2:] = ['—', '—']
        lines.append('| ' + ' | '.join([GAME_LABEL[game], *exact, *neural]) + ' |')
    lines += ['', '## Stability', '']
    endurance = sorted(root.glob('endurance/*/*/trace.jsonl*'))
    if endurance:
        for path in endurance:
            rows = read_trace(path)
            losses = sum(bool(row['exceeded_accuracy_gate']) for row in rows)
            lines.append(f"- {path.parent.relative_to(root)} reached {rows[-1]['rounds']:,} rounds "
                         f"with {losses} evaluations above or at its accuracy gate.")
    else:
        try:
            assert_matrix_passes(matrix)
        except ValueError as exc:
            lines.append(f'Endurance is gated. The first outstanding criterion is `{exc}`.')
        else:
            lines.append('The accuracy matrix passes. Endurance has no archived observations.')
    lines += ['', '[Rounds plot](convergence-rounds.png) · [Wall-clock plot](convergence-seconds.png) · '
              '[Matched-budget observations](matched-budgets.json) · [Trace summaries](summary.json) · '
              '[Topology comparison](trajectory-parity.json) · [Method](../../docs/four-quadrant-convergence.md)', '']
    return '\n'.join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    (args.root / 'README.md').write_text(make_report(args.root))
    (args.root / 'matched-budgets.json').write_text(json.dumps(collect_budget_samples(args.root), indent=2) + '\n')


if __name__ == '__main__':
    main()
