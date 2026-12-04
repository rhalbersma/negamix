# SPDX-License-Identifier: BSL-1.0
"""Bitwise check that the optional alpha of `audit_leduc_phase_c.experiment` leaves the certified LP3 C-tiny,
D-tiny and E-avg paths unchanged: the base revision's module and the working one replay two fits from the same
certified parents; rows and the fit-2 checkpoints must agree bit for bit, and the rows must match the recorded
traces to 1e-12 native units.

usage: audit_lp3_e_current_noop.py BASE_REVISION SEED"""
import contextlib, gzip, importlib.util, io, json, subprocess, sys, tempfile
from pathlib import Path
import torch
import audit_lp3_e_current as cur
import audit_leduc_phase_c as modified
source = tempfile.NamedTemporaryFile('w', suffix='.py', delete=False)
source.write(subprocess.check_output(['git', 'show', f'{sys.argv[1]}:training/audit_leduc_phase_c.py'], text=True,
                                     cwd=cur.ROOT)); source.close()
spec = importlib.util.spec_from_file_location('phase_c_base', source.name); head = importlib.util.module_from_spec(spec); spec.loader.exec_module(head)
P = cur.PRIORITY
def trace(paths):
    t = tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False)
    for p in paths: t.write(p.read_text())
    t.close(); return Path(t.name)
seed = int(sys.argv[2])
cases = {'C': ('C-tiny', 160, 'B3R', [[P/f'leduc-lp3-window-{s}.jsonl'] for s in (0, 42)]),
         'D': ('D-tiny', 32, 'C-tiny', [[P/f'leduc-lp3-c-{s}.jsonl', P/f'leduc-lp3-c-window-{s}.jsonl'] for s in (0, 42)]),
         'E': ('E-avg', 32, 'D-tiny', [[P/f'leduc-lp3-d-{s}.jsonl'] for s in (0, 42)])}
record = cur.load(cur.MATRIX)['games']['lp3']['B']
index = cur.local_artifacts()
def go(module, stage):
    recipe, end, parent_recipe, groups = cases[stage]
    parent = module.paired([trace(g) for g in groups], end, parent_recipe)[seed]
    blobs = cur.LocalBlobs(); out = io.StringIO()
    old = module.restore_archived, cur.priority.subprocess
    module.restore_archived = lambda run, a: run.restore(index[a['sha256']]); cur.priority.subprocess = blobs
    try:
        cur.seeded(seed)
        with contextlib.redirect_stdout(out): module.experiment(parent, record, seed, 2, recipe, None, stage)
    finally:
        module.restore_archived, cur.priority.subprocess = old
    rows = [json.loads(l) for l in out.getvalue().splitlines()]
    data = torch.load(gzip.open(io.BytesIO(blobs.payloads[rows[-1]['checkpoint']['blob']])), weights_only=False)
    return rows, data
result = {}
for stage in 'CDE':
    (ra, da), (rb, db) = go(head, stage), go(modified, stage)
    strip = lambda rs: [{k: v for k, v in r.items() if k not in ('elapsed_s', 'checkpoint')} for r in rs]
    same_rows = strip(ra) == strip(rb)
    fields = ('state', 'playing', 'optimizers', 'playing_optimizers', 'adam_playing', 'fits_done', 'schedule_rounds', 'setup', 'cfg')
    same_ckpt = all(cur.tensors_equal(da[k], db[k]) for k in fields) and cur.tensors_equal(da['calibration_experiment']['rng'], db['calibration_experiment']['rng'])
    recorded = {'C': f'leduc-lp3-c-{seed}.jsonl', 'D': f'leduc-lp3-d-{seed}.jsonl', 'E': f'leduc-lp3-e-avg-{seed}.jsonl'}[stage]
    old = [json.loads(l) for l in (P/recorded).read_text().splitlines()]
    old = {r['fit']: r for r in old if r.get('recipe') == cases[stage][0] and r.get('fit')}
    gap = max(v for r in rb[1:] for v in cur.numeric_gap(old[r['fit']], r).values())
    assert same_rows and gap <= 1e-12, (stage, gap)
    result[stage] = dict(recipe=cases[stage][0], rows_bitwise=same_rows, recorded_max_abs_native=gap, checkpoint_bitwise=same_ckpt, rows=len(ra),
                         endpoint_mbb=1e3*max(rb[-1][k] for k in cur.priority.CONTEXTS))
print(json.dumps(dict(base=sys.argv[1], seed=seed, fits=2, comparison=result)))
