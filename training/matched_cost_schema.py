# SPDX-License-Identifier: BSL-1.0
"""Measurement records of the matched-cost harness (design section 6; schema results/matched-cost/schema/
point.schema.json): structural validation against the schema (a dependency-free subset of JSON Schema: type,
required, properties, enum, const, items, minimum, exclusiveMinimum) and the semantic rules:

* wall components sum to `cost.wall_ns.total` within 1%, every cost and certification counter is finite and >= 0;
* the score-cost pairing is legal (design 5.4): a mixture score needs a summed-over-S cost, a single best-first seed
  its own single-seed cost, a deterministic depth-first profile its own (deterministic) cost;
* every record names the lifecycle level of its cost, and the L1 maximum equals `per_decision_max`;
* a certifiable record has every required gate passed, counted memory, a PLAN-declared `decision_budget`, and is
  not a smoke record.

`write_record` validates before an atomic write; a smoke record is never written under results/. Failures raise
`native_s0_driver.InvalidReport` (exit code 5); gate refusals are `Refusal` (exit code 3).
"""

import json
import math
from pathlib import Path

from native_s0_driver import InvalidReport

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT/'results'/'matched-cost'/'schema'/'point.schema.json'
WALL = ('inference', 'optimization', 'allocation', 'correction', 'stitching', 'dispatch', 'other')
CERT = ('construction', 'evaluation', 'invalidation')
TYPES = {'object': dict, 'array': list, 'string': str, 'boolean': bool, 'null': type(None)}


def schema():
    return json.loads(SCHEMA_PATH.read_text())


def _type_ok(value, t):
    if t == 'integer':
        return isinstance(value, int) and not isinstance(value, bool)
    if t == 'number':
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, TYPES[t])


def structural(value, spec, path='$', problems=None):
    problems = [] if problems is None else problems
    t = spec.get('type')
    if t is not None:
        ts = t if isinstance(t, list) else [t]
        if not any(_type_ok(value, x) for x in ts):
            problems.append(f'{path}: type {type(value).__name__}, expected {t}')
            return problems
    if 'const' in spec and value != spec['const']:
        problems.append(f'{path}: {value!r} != {spec["const"]!r}')
    if 'enum' in spec and value not in spec['enum']:
        problems.append(f'{path}: {value!r} not in {spec["enum"]}')
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if 'minimum' in spec and value < spec['minimum']:
            problems.append(f'{path}: below minimum')
        if 'exclusiveMinimum' in spec and not value > spec['exclusiveMinimum']:
            problems.append(f'{path}: not above {spec["exclusiveMinimum"]}')
    if isinstance(value, dict):
        for key in spec.get('required', []):
            if key not in value:
                problems.append(f'{path}: missing {key}')
        for key, sub in spec.get('properties', {}).items():
            if key in value:
                structural(value[key], sub, f'{path}.{key}', problems)
    if isinstance(value, list) and 'items' in spec:
        for k, item in enumerate(value):
            structural(item, spec['items'], f'{path}[{k}]', problems)
    return problems


def _counters(value, path, problems):
    if isinstance(value, dict):
        for k, v in value.items():
            _counters(v, f'{path}.{k}', problems)
    elif isinstance(value, list):
        for k, v in enumerate(value):
            _counters(v, f'{path}[{k}]', problems)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value) or value < 0:
            problems.append(f'{path}: {value} is not a finite nonnegative counter')


def semantic(record):
    problems = []
    cost = record['cost']
    wall = cost['wall_ns']
    parts = sum(wall[k] for k in WALL) + sum(wall['certification'][k] for k in CERT)
    if abs(parts - wall['total']) > .01*max(wall['total'], 1):
        problems.append(f'wall components sum to {parts}, total {wall["total"]}')
    for key in ('wall_ns', 'work', 'memory'):
        _counters(cost[key], f'$.cost.{key}', problems)
    _counters(record.get('certification', {}), '$.certification', problems)
    score, pairing = record['deployed']['score_kind'], cost['pairing']
    if pairing['score_kind'] != score:
        problems.append('cost.pairing.score_kind differs from deployed.score_kind')
    allocation = record['arm']['allocation']
    if score == 'mixture' and pairing['cost_kind'] != 'summed-over-S':
        problems.append('a mixture score must be paired with the summed construction cost over S (design 5.4)')
    if score == 'single' and allocation == 'best-first' and pairing['cost_kind'] != 'single-seed':
        problems.append("a single best-first seed's score must be paired with that seed's own cost")
    if allocation != 'best-first' and pairing['cost_kind'] != 'deterministic':
        problems.append('a deterministic arm is paired with its own deterministic cost')
    life = record['lifecycle']
    if life['L1']['max_ns'] != wall['per_decision_max']:
        problems.append('lifecycle.L1.max_ns differs from cost.wall_ns.per_decision_max')
    if record.get('certifiable'):
        failed = [g for g, v in record['gates'].items() if v.get('status') not in ('pass', 'not-applicable')]
        if failed:
            problems.append(f'certifiable record with failed gates {failed}')
        if record.get('smoke'):
            problems.append('a smoke record cannot be certifiable')
        if record['budget'].get('source') != 'plan':
            problems.append('certifiable records need the PLAN-declared decision_budget')
        if cost['memory'].get('absolute_peak_allocated_bytes') is None:
            problems.append('certifiable records need counted memory (the allocation counter)')
    return problems


def validate(record):
    problems = structural(record, schema()) + (semantic(record) if not structural(record, schema()) else [])
    if problems:
        raise InvalidReport('; '.join(problems[:8]))
    return record


def write_record(path, record):
    path = Path(path).resolve()
    if record.get('smoke') and (ROOT/'results') in path.parents:
        raise InvalidReport('smoke records are never written under results/')
    validate(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)
    return path
