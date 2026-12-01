"""Archive complete, checkpoint-aligned measurements and test matched trajectories. BSL-1.0."""

from argparse import ArgumentParser
import gzip
import io
import json
from pathlib import Path
import shutil

import torch

from quadrant_matrix import read_trace, summarize
from quadrant_parity import digest


EXCLUDED = ('neural_batches', 'training_history_passes', 'evaluation_history_passes', 'training_seconds',
            'evaluation_seconds', 'fit_seconds', 'seconds', 'generated_edges', 'discovery_edges',
            'peak_rss_bytes', 'topology_array_bytes')


def checkpoint(path):
    with gzip.open(path, 'rb') as stream:
        return torch.load(stream, weights_only=False)


def archive(root, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for description in ('parity.json', 'tests.log'):
        shutil.copyfile(root / description, destination / description)
    for folder in ('charts', 'controls'):
        if (root / folder).is_dir():
            shutil.copytree(root / folder, destination / folder, dirs_exist_ok=True)
    for source in sorted(root.glob('*/*/checkpoint.pt.gz')):
        target = destination / source.parent.relative_to(root)
        payload = source.read_bytes()
        data = torch.load(io.BytesIO(gzip.decompress(payload)), weights_only=False)
        rows = [row for row in read_trace(source.with_name('trace.jsonl'))
                if row['rounds'] <= data['progress']['rounds']]
        assert rows[-1]['rounds'] == data['progress']['rounds']
        target.mkdir(parents=True, exist_ok=True)
        (target / source.name).write_bytes(payload)
        for snapshot in source.parent.glob('first-*.pt.gz'):
            shutil.copyfile(snapshot, target / snapshot.name)
        trace = ''.join(json.dumps(row) + '\n' for row in rows)
        (target / 'trace.jsonl.gz').write_bytes(gzip.compress(trace.encode(), mtime=0))


def compare(root):
    results = {}
    for first, second in (('q1', 'q2'), ('q3', 'q4'), ('q3-joint', 'q4-joint'),
                          ('q3-512', 'q4-512')):
        for a in sorted((root / first).glob('*/checkpoint.pt.gz')):
            name = a.parent.name
            b = root / second / name / a.name
            if not b.exists():
                continue
            left, right = checkpoint(a), checkpoint(b)
            base = [read_trace(path.with_name('trace.jsonl.gz')) for path in (a, b)]
            r1, r2 = [{row['rounds']: row for row in bench} for bench in base]
            horizon = min(max(r1), max(r2))
            common = sorted(r1.keys() & r2.keys())
            if first.startswith('q3') and set(r1) != set(range(0, max(r1)+1, 17)):
                raise AssertionError(f'missing neural rounds for {first}/{name}')
            if first.startswith('q3') and set(r2) != set(range(0, max(r2)+1, 17)):
                raise AssertionError(f'missing neural rounds for {second}/{name}')
            max_errors = {}
            for t in common:
                for key in r1[t].keys() & r2[t].keys():
                    if key not in EXCLUDED:
                        error = abs(r1[t][key] - r2[t][key])
                        max_errors[key] = max(error, max_errors.get(key, 0.))
                        if error:
                            raise AssertionError((first, second, name, t, key, error))
            identical = max(r1) == max(r2)
            if identical:
                for x, y in zip(left['state'], right['state'], strict=True):
                    if digest(x) != digest(y):
                        raise AssertionError((first, name, 'strategic state'))
                for head in ('current', 'deployed'):
                    if left[head] is not None:
                        for key, x in left[head].items():
                            if digest(x) != digest(right[head][key]):
                                raise AssertionError((first, name, head, key))
            results[f'{first}/{name}'] = dict(shared_round=horizon, matched_evaluations=len(common),
                                            final_tensors_identical=identical, max_errors=max_errors)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    archive(args.root, args.destination)
    for name, value in (('summary', summarize(args.destination)), ('trajectory-parity', compare(args.destination))):
        (args.destination / f'{name}.json').write_text(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    main()
