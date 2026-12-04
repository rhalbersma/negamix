# SPDX-License-Identifier: BSL-1.0
"""The versioned B-AT driver leaves the archived recipes unchanged.

The archived LP13 Phase B entry script (`audit_leduc_lp13_phase_b.py`, recipe LP13-BR = B3R from the certified
A3R fit-96 state) and `calibrate_lp13.py --recipe B3R` are run side by side on the same machine from the
hash-verified local checkpoint. Every exact score must agree bit for bit, and both must reproduce the recorded
trace within the archive's 1e-12 tolerance (the recorded run used another machine, so its floating-point
rounding can differ in the last digits)."""
import contextlib
import io
import json
import sys

import numpy as np
import pytest
import torch

import audit_leduc_lp13_phase_b as archived
import calibrate_lp13
from audit_lp13_common import CHECKPOINTS, CONTEXTS, MATRIX, PRIORITY, sha256

KEYS = (*CONTEXTS, 'exact_average', 'exact_current', 'teacher_average', 'adam', 'teacher_rounds')


def local_restore(run, artifact):
    """`restore_archived` from the hash-verified local copy instead of the GitHub blob store."""
    match = [p for p in CHECKPOINTS.glob('*.pt.gz') if sha256(p) == artifact['sha256']]
    assert len(match) == 1
    return run.restore(match[0])


def run_main(main, argv, monkeypatch):
    monkeypatch.setattr(sys, 'argv', argv)
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        main()
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.startswith('{')]


@pytest.mark.parametrize('seed', [0])
def test_b3r_entry_is_bitwise_the_archived_recipe(seed, tmp_path, monkeypatch):
    torch.set_num_threads(1)
    fits = 2
    monkeypatch.setattr(archived, 'restore_archived', local_restore)
    monkeypatch.setattr(archived, 'archive', lambda *a, **k: None)
    old = run_main(archived.main, ['x', str(MATRIX), *(str(PRIORITY/f'leduc-lp13-range-{s}.jsonl') for s in (0, 42)),
                                   '--seed', str(seed), '--parent-fit', '96', '--fits', str(fits)], monkeypatch)
    old = [r for r in old if r.get('fit')]
    output = tmp_path/'trace.jsonl'
    run_main(calibrate_lp13.main, ['x', '--seed', str(seed), '--recipe', 'B3R', '--parent', 'A3R-096',
                                   '--fits', str(fits), '--save-dir', str(tmp_path/'ck'), '--output', str(output)],
             monkeypatch)
    new = [r for r in map(json.loads, output.read_text().splitlines()) if r.get('fit')]
    recorded = {r['fit']: r for r in map(json.loads, (PRIORITY/f'leduc-lp13-b-{seed}.jsonl').read_text().splitlines())
                if r.get('fit')}
    assert [r['fit'] for r in old] == [r['fit'] for r in new] == list(range(1, fits+1))
    for a, b in zip(old, new):
        assert all(a[k] == b[k] for k in KEYS), {k: a[k]-b[k] for k in KEYS}
        assert all(abs(b[k]-recorded[b['fit']][k]) < 1e-12 for k in KEYS)
    # The anchored transit is off in B3R, and the lifetime clock is kept.
    assert all(r['clock'] == 'lifetime' and 'transit_t' not in r for r in new)
    assert np.isclose(new[0]['lr'], 1e-3*(1 + (11424 + 17)/16)**-.5)
