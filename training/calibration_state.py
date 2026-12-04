# SPDX-License-Identifier: BSL-1.0
"""Immutable evidence and strict stage gates for the Negamix calibration ladder."""
import hashlib
import json
import math
from pathlib import Path

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13', 'lp3', 'lp13', 'ld6', 'mia')
LABELS = dict(zip(GAMES, ('MP', 'RPS', 'RPS*', 'KP3', 'KP13', 'LP3', 'LP13', 'LD6', 'Mia')))
STAGES = ('G0', 'G1', 'A', 'B', 'C', 'D', 'E', 'S0')
SEEDS = (0, 42)
WINDOW = 32
CONTEXTS = ('teacher_conditioned', 'autonomous_own', 'autonomous_learned')
START = {
    'pennies': (128, 32, 'negamix', 'equal'),
    'rps': (128, 32, 'negamix', 'equal'),
    'perturbed': (128, 32, 'negamix', 'equal'),
    'kuhn': (128, 32, 'negamix', 'equal'),
    'kuhn13': (128, 32, 'negamix', 'equal'),
    'lp3': (256, 64, 'negamix', 'equal'),
    'lp13': (128, 64, 'sog', 'sog-pv'),
    'ld6': (256, 64, 'negamix', 'equal'),
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def identifier(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def component(path, base):
    return {'path': path.resolve().relative_to(base.resolve()).as_posix(), 'sha256': digest(path)}


def verified(base, evidence):
    path = (base/evidence['path']).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file() or digest(path) != evidence['sha256']:
        raise ValueError(f"missing or incompatible artifact {evidence['path']}")
    return path


def dependencies(root, names):
    return {name: digest(root/name) for name in sorted(set(names))}


def check_dependencies(root, expected):
    return all((root/name).is_file() and digest(root/name) == checksum
               for name, checksum in expected.items())


def window_result(rows, contexts, target, window=WINDOW):
    recent = rows[-window:]
    if (len(recent) != window or
            [r['fit'] for r in recent] != list(range(recent[-1]['fit']-window+1, recent[-1]['fit']+1))):
        return {'passed': False, 'reason': 'requires 32 consecutive evaluated fits'}
    if any(not isinstance(r.get(k), (int, float)) or not math.isfinite(r[k]) or r[k] < 0
           for r in recent for k in contexts):
        return {'passed': False, 'reason': 'missing or invalid deployment score'}
    if any('adam_steps' in row for row in recent):
        clocks = [row.get('adam_steps') for row in recent]
        if (any(not isinstance(t, int) for t in clocks) or
                any(after-before != 128 for before, after in zip(clocks, clocks[1:]))):
            return {'passed': False, 'reason': 'Adam clock does not cover consecutive fits'}
    worst = {k: max(r[k] for r in recent) for k in contexts}
    return {'passed': max(worst.values()) < target, 'first': recent[0]['fit'], 'last': recent[-1]['fit'],
            'worst': worst, 'final': {k: recent[-1][k] for k in contexts}}


def paired_gate(traces, contexts, target):
    if set(traces) != set(SEEDS):
        return {'passed': False, 'reason': 'both seeds must complete the same rung'}
    reviews = {str(seed): window_result(rows, contexts, target) for seed, rows in traces.items()}
    return {'passed': all(r['passed'] for r in reviews.values()), 'seeds': reviews}


def check_catalog_record(record, root, storage, parent=None):
    if record.get('status') != 'Certified':
        return record
    if not check_dependencies(root, record['dependencies']):
        return {'status': 'Blocked', 'reason': 'certified implementation changed'}
    if parent is not None and record.get('parent') != identifier(parent):
        return {'status': 'Blocked', 'reason': 'reference depends on a different game certificate'}
    try:
        for artifact in record['artifacts']:
            verified(storage, artifact)
    except ValueError as exc:
        return {'status': 'Blocked', 'reason': str(exc)}
    return record
