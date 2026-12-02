# SPDX-License-Identifier: BSL-1.0
"""Compare the reproduced Phase C results with the pinned originals."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def compare(base, replay):
    checks = {}
    for path in sorted(base.glob('c2_*.npz')):
        with np.load(path) as old, np.load(replay/path.name) as new:
            if old.files != new.files:
                raise ValueError(f'C2 fields differ for {path.name}')
            delta = max(float(np.max(abs(old[k]-new[k])/(1+abs(old[k])))) for k in old.files)
            if delta > 5e-9:
                raise AssertionError((path.name, delta))
            checks[path.stem] = dict(length=len(old[old.files[0]]), max_normalized_difference=delta)
    for path in sorted(base.glob('c3_*.json')):
        old, new = read(path), read(replay/path.name)
        if path.stem == 'c3_clones':
            delta = max(abs(old[k][0]-new[k][0]) for k in old)
            if any(old[k][1] != new[k][1] for k in old):
                raise AssertionError('cloned run intervention counts differ')
            for n in (45, 38, 58):
                for exponent in (0.5, 1.0):
                    label = f'{n}_{exponent}_'
                    assert new[label+'pdcfr+'] == new[label+'B'] == new[label+'DB']
            checks[path.stem] = dict(max_absolute_difference=delta, intervention_counts_match=True)
            continue
        for variant in old:
            if variant != 'M':
                a = {k: v for k, v in old[variant].items() if k != 'seconds'}
                b = {k: v for k, v in new[variant].items() if k != 'seconds'}
                assert a == b, (path.name, variant)
        checks[path.stem] = dict(all_non_M_results_match=True,
                                 always_M_NC=[old['M']['final_NC'], new['M']['final_NC']])
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    args = parser.parse_args()
    base = Path(__file__).with_name('results')
    print(json.dumps(compare(base, args.replay), indent=2))
