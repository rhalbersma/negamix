# SPDX-License-Identifier: BSL-1.0
"""Checkpoints of the retained-regret representation (S10d'.1).

A retained checkpoint stores the signed regret R~ under its own key, `retained_regret`, next to a
representation tag and nu. It deliberately has no `regret` and no positional `arr_*` arrays, so a
loader of clipped (control) checkpoints fails on it with a KeyError instead of silently reading
signed values as Q.

Loading a clipped checkpoint into the retained representation is rejected unless the caller asks
for the explicit conversion R~ := Q (`convert_clipped=True`). The conversion loses every negative
history, but by C5 Theorem 1 the continued trajectory is the control's exactly: [R~]_+ == Q at the
restart and the induction runs from there.

Mia uses the same rule with its own learner checkpoint (`mia_native.save` layout); the retained
version is tagged so that `mia_native.load` rejects it ('unsupported Mia checkpoint version').
"""
import json
from pathlib import Path

import numpy as np

REPRESENTATION = 'negamix.retained-regret/1'
MIA_VERSION = 'retained-1'
FIELDS = ('current', 'retained_regret', 'average', 'innovation')


def from_clipped(regret):
    """R~ := Q, refusing anything that cannot be clipped regret."""
    regret = np.asarray(regret, dtype=np.float64)
    if not np.all(regret >= 0.):
        raise ValueError('clipped regret must be nonnegative (is this a retained array?)')
    return regret.copy()


def to_clipped(retained):
    """Q := [R~]_+ (lossy), with numba's select: every zero is +0."""
    retained = np.asarray(retained, dtype=np.float64)
    return np.where(retained > 0., retained, 0.)


def save(path, state, *, nu, schedule, rounds, regret_clock=None, average_clock=None, budget=None):
    """Write the four retained arrays, nu, the schedule, the clocks and an optional guard budget
    (`PredictionBudget.snapshot()` tuple). Atomic replacement, as mia_native.save."""
    path = Path(path)
    arrays = dict(zip(FIELDS, state, strict=True))
    meta = dict(representation=REPRESENTATION, nu=float(nu), schedule=schedule, rounds=int(rounds),
                regret_clock=int(rounds if regret_clock is None else regret_clock),
                average_clock=int(rounds if average_clock is None else average_clock),
                budget=None if budget is None else [float(budget[0]), int(budget[1]), int(budget[2]),
                                                    [int(x) for x in budget[3]], int(budget[4])])
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as file:
        np.savez(file, metadata=json.dumps(meta), **arrays)
    temp.replace(path)


def _clipped_state(data):
    keys = data.files
    if all(k in keys for k in ('current', 'regret', 'average', 'innovation')):  # four_quadrant_cfr.save
        return tuple(data[k] for k in ('current', 'regret', 'average', 'innovation'))
    if all(f'arr_{i}' in keys for i in range(4)):  # np.savez(path, *state, ...)
        return tuple(data[f'arr_{i}'] for i in range(4))
    raise ValueError('unrecognized checkpoint layout')


def load(path, *, nu, schedule=None, convert_clipped=False):
    """Return (state, meta). `state` holds R~ in slot 1. A clipped checkpoint is rejected unless
    `convert_clipped`; a retained checkpoint with another nu or schedule is rejected."""
    with np.load(path, allow_pickle=False) as data:
        if 'metadata' in data.files and json.loads(data['metadata'].item()).get('representation') == REPRESENTATION:
            meta = json.loads(data['metadata'].item())
            if meta['nu'] != float(nu):
                raise ValueError(f'retained checkpoint has nu={meta["nu"]}, not {nu}: its negative history '
                                 'was accumulated under another rule')
            if schedule is not None and meta['schedule'] != schedule:
                raise ValueError('retained checkpoint has another schedule')
            return tuple(np.array(data[k]) for k in FIELDS), meta
        if not convert_clipped:
            raise ValueError('clipped (control) checkpoint: pass convert_clipped=True to convert R~ := Q')
        current, regret, average, innovation = (np.array(x) for x in _clipped_state(data))
        meta = dict(representation=REPRESENTATION, nu=float(nu), schedule=schedule, converted_from='clipped')
        for key in ('iteration', 'rt', 'at', 'account', 'accepted', 'mode'):
            if key in data.files:
                meta[key] = data[key].tolist()
        return (current, from_clipped(regret), average, innovation), meta


# Mia learner (mia_autonomous.Learner with a retained kernel).

def save_mia(learner, path, nu):
    from mia import states
    from mia_cfr import MODES
    path = Path(path)
    metadata = dict(version=MIA_VERSION, representation=REPRESENTATION, nu=float(nu), mode=MODES[learner.mode],
                    method=learner.method, calls=learner.calls, cache_hits=learner.cache_hits,
                    backups=learner.backups)
    arrays = {}
    keys = states()
    for i, key in enumerate(keys):
        for slot, x in enumerate(learner.tables[key]):
            arrays[f'retained_{i}_{slot}' if slot in (2, 3) else f'table_{i}_{slot}'] = x
        arrays[f'used_{i}'] = learner.used[key]
    arrays.update(values=[learner.values[k] for k in keys], clocks=[learner.clocks[k] for k in keys],
                  accounts=[learner.account[k] for k in keys], accepted=[learner.accepted[k] for k in keys],
                  precision=[learner.precision[k] for k in keys])
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as file:
        np.savez_compressed(file, metadata=json.dumps(metadata), **arrays)
    temp.replace(path)


def load_mia(path, nu, kernel, *, convert_clipped=False):
    """Rebuild a retained Mia learner. A version-1 (clipped) checkpoint is converted R~ := Q only
    when asked; otherwise rejected."""
    from mia import states
    from mia_autonomous import Learner
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data['metadata'].item())
        if meta['version'] == MIA_VERSION:
            if meta['nu'] != float(nu):
                raise ValueError('retained Mia checkpoint has another nu')
            regret_key = 'retained'
        elif meta['version'] == 1:
            if not convert_clipped:
                raise ValueError('clipped Mia checkpoint: pass convert_clipped=True to convert R~ := Q')
            regret_key = 'table'
        else:
            raise ValueError('unsupported Mia checkpoint version')
        keys = states()
        values = data['values']
        pinned = dict(zip(keys, values, strict=True)) if meta['method'] == 'pinned' else None
        learner = Learner(meta['mode'], meta['method'], pinned, kernel=kernel)
        learner.calls, learner.cache_hits, learner.backups = (meta[k] for k in ('calls', 'cache_hits', 'backups'))
        for i, key in enumerate(keys):
            for slot, x in enumerate(learner.tables[key]):
                if slot in (2, 3):
                    stored = data[f'{regret_key}_{i}_{slot}']
                    x[:] = stored if regret_key == 'retained' else from_clipped(stored)
                else:
                    x[:] = data[f'table_{i}_{slot}']
            learner.used[key][:] = data[f'used_{i}']
            learner.values[key] = float(values[i])
        for attribute, array in (('clocks', 'clocks'), ('account', 'accounts'),
                                 ('accepted', 'accepted'), ('precision', 'precision')):
            setattr(learner, attribute, dict(zip(keys, data[array], strict=True)))
    return learner
