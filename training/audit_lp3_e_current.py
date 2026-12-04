# SPDX-License-Identifier: BSL-1.0
"""LP3 E-current recovery: parity, exact tabular teacher controls and neural admission replays.

Subcommands (one CPU thread each):
  parity   restore the certified D-tiny fit-32 transition and replay the failed E-tiny four-fit trial with the
           unchanged `audit_leduc_phase_c.experiment`, comparing every recorded value and the fit-4 checkpoint;
  tabular  the same PDCFR+ teacher with exact tabular play: no admission, exact current-iterate proposals or
           exact realization-average proposals, at alpha in {1/4096, 1/256, 1/16}, scored exactly every round;
  cold     the teacher from its B cold start without any admission, checked against the recorded B/B3R rounds;
  neural   the E-current loop (playing network as proposal, current targets) at a chosen alpha, for more fits.

Checkpoints are restored from the local LP3 archive after a sha256 check and new ones are hashed locally (no
blob upload). The optimizer, the prediction and every recipe parameter are unchanged.
"""
import argparse
import base64
import contextlib
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import audit_leduc_phase_c as phase_c
import audit_leduc_priority as priority
from calibration_state import load
from closed_loop_graph import MaterializedBackend
from generic_neural_tree import policy

ROOT = Path(__file__).resolve().parents[1]
PRIORITY = ROOT/'results/calibration/leduc-priority'
MATRIX = ROOT/'results/calibration/report/matrix.json'
BATCH = 17
WINDOW = 32
GATE_MBB = 1.
ALPHAS = {'0': 0., '4096': 1/4096, '256': 1/256, '16': 1/16}


# --- generic window statistics -------------------------------------------------------------------------------

def longest_below(values, gate):
    """Length and start of the longest run of consecutive entries strictly below the gate."""
    best = start = run = 0
    for k, value in enumerate(values):
        run = run + 1 if value < gate else 0
        if run > best:
            best, start = run, k - run + 1
    return best, start


def first_window(values, gate, window):
    """Index (0-based) of the entry completing the first `window` consecutive entries below the gate, or None."""
    run = 0
    for k, value in enumerate(values):
        run = run + 1 if value < gate else 0
        if run >= window:
            return k
    return None


def describe_series(rounds, per_round, fit_rounds, per_fit, gate=GATE_MBB, window=WINDOW, batch=BATCH):
    """Sub-gate statistics of a current-iterate trajectory sampled every round and at fit boundaries (mBB)."""
    per_round, per_fit = np.asarray(per_round), np.asarray(per_fit)
    above = np.nonzero(per_round >= gate)[0]
    longest, start = longest_below(per_round, gate)
    fits_longest, fits_start = longest_below(per_fit, gate)
    done = first_window(per_fit, gate, window)
    return dict(first_round=int(rounds[0]), last_round=int(rounds[-1]),
                fraction_rounds_below=float(np.mean(per_round < gate)),
                fraction_fits_below=float(np.mean(per_fit < gate)),
                last_round_at_or_above=None if len(above) == 0 else int(rounds[above[-1]]),
                longest_rounds_below=int(longest),
                longest_rounds_below_start=None if longest == 0 else int(rounds[start]),
                longest_windows_equivalent=longest/(window*batch),
                longest_fits_below=int(fits_longest),
                longest_fits_below_start_round=None if fits_longest == 0 else int(fit_rounds[fits_start]),
                first_window_end_round=None if done is None else int(fit_rounds[done]),
                first_window_end_fit=None if done is None else int(done + 1),
                endpoint=float(per_fit[-1]), last_window_max=float(per_fit[-window:].max()),
                maximum=float(per_round.max()), median=float(np.median(per_round)))


# --- artifact handling (local, sha256-checked) ------------------------------------------------------------------

def local_artifacts(*folders):
    folders = folders or (PRIORITY/'checkpoints',)
    return {hashlib.sha256(p.read_bytes()).hexdigest(): p
            for folder in folders if folder.is_dir() for p in sorted(folder.glob('*.pt.gz'))}


class LocalBlobs:
    """Stand-in for the blob upload in `audit_leduc_priority.archive`: hashes the payload as git would and keeps
    the bytes (in memory, or under `folder`); every other command goes to the real subprocess."""

    def __init__(self, folder=None):
        self.folder, self.payloads = folder, {}

    def check_output(self, cmd, input=None, **kwargs):
        if cmd[:3] != ['gh', 'api', 'repos/rhalbersma/negamix/git/blobs'] or input is None:
            return subprocess.check_output(cmd, input=input, **kwargs)
        data = base64.b64decode(json.loads(input)['content'])
        sha = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        self.payloads[sha] = data
        if self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder/f'{sha}.pt.gz').write_bytes(data)
        return json.dumps(dict(sha=sha)).encode()


@contextlib.contextmanager
def local_storage(blobs):
    """Route checkpoint restores to the verified local archive and checkpoint uploads to `blobs`."""
    index = local_artifacts(PRIORITY/'checkpoints', *(() if blobs.folder is None else (blobs.folder,)))
    original_restore, original_subprocess = phase_c.restore_archived, priority.subprocess

    def restore(run, artifact):
        path = index.get(artifact['sha256'])
        if path is None:
            raise FileNotFoundError(f"artifact {artifact['sha256']} is not in the local LP3 archive")
        return run.restore(path)

    phase_c.restore_archived, priority.subprocess = restore, blobs
    try:
        yield index
    finally:
        phase_c.restore_archived, priority.subprocess = original_restore, original_subprocess


def seeded(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)


def transition(seed):
    traces = [PRIORITY/f'leduc-lp3-d-{s}.jsonl' for s in (0, 42)]
    parent = phase_c.paired(traces, 32, 'D-tiny')[seed]
    record = load(MATRIX)['games']['lp3']['B']
    return parent, record


def run_experiment(seed, fits, recipe, alpha, blobs, capture=True, resume=None):
    """`audit_leduc_phase_c.experiment` for stage E from D-tiny fit 32 (or from the `resume` row's checkpoint);
    rows are captured from its stdout (or streamed to it)."""
    seeded(seed)
    parent, record = transition(seed)
    out = io.StringIO() if capture else sys.stdout
    with local_storage(blobs), contextlib.redirect_stdout(out):
        phase_c.experiment(parent, record, seed, fits, recipe, resume, 'E', alpha=alpha)
    return [json.loads(line) for line in out.getvalue().splitlines()] if capture else None


# --- parity ---------------------------------------------------------------------------------------------------

def numeric_gap(recorded, measured, skip=('elapsed_s',)):
    gaps = {}
    for key, value in recorded.items():
        if key in skip or isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        gaps[key] = abs(float(measured[key]) - float(value))
    return gaps


def max_difference(a, b):
    """Largest absolute elementwise difference between two nested checkpoint structures (inf on a mismatch)."""
    if isinstance(a, (torch.Tensor, np.ndarray)):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return float(np.abs(a - b).max(initial=0.)) if a.shape == b.shape else float('inf')
    if isinstance(a, dict):
        return max((max_difference(a[k], b[k]) for k in a), default=0.) if a.keys() == b.keys() else float('inf')
    if isinstance(a, (list, tuple)):
        return max(map(max_difference, a, b), default=0.) if len(a) == len(b) else float('inf')
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return abs(a - b)
    return 0. if a == b else float('inf')


def tensors_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(tensors_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(tensors_equal, a, b))
    return a == b


def parity(seed):
    recorded = [json.loads(line) for line in (PRIORITY/f'leduc-lp3-e-{seed}.jsonl').read_text().splitlines()]
    blobs = LocalBlobs()
    start = perf_counter()
    rows = run_experiment(seed, 4, 'E-tiny', None, blobs)
    header, fits = rows[0], rows[1:]
    gaps = {f'baseline.{k}': v for k, v in numeric_gap(recorded[0]['baseline'], header['baseline']).items()}
    gaps.update({f'header.{k}': v for k, v in numeric_gap(recorded[0], header).items()})
    for old, new in zip(recorded[1:], fits, strict=True):
        assert old['fit'] == new['fit']
        gaps.update({f"fit{old['fit']}.{k}": v for k, v in numeric_gap(old, new, ('elapsed_s',)).items()})
    with gzip.open(io.BytesIO(blobs.payloads[fits[-1]['checkpoint']['blob']]), 'rb') as s:
        mine = torch.load(s, weights_only=False)
    with gzip.open(PRIORITY/f'checkpoints/lp3-E-tiny-{seed}-004.pt.gz', 'rb') as s:
        theirs = torch.load(s, weights_only=False)
    fields = ('state', 'playing', 'optimizers', 'playing_optimizers', 'adam_playing', 'fits_done',
              'schedule_rounds', 'setup', 'cfg')
    checkpoint = {k: tensors_equal(mine[k], theirs[k]) for k in fields}
    difference = {k: max_difference(mine[k], theirs[k]) for k in fields}
    checkpoint['rng'] = tensors_equal(mine['calibration_experiment']['rng'],
                                      theirs['calibration_experiment']['rng'])
    endpoint = fits[-1]
    worst = max(gaps, key=gaps.get)
    return dict(seed=seed, parent_sha256=header['checkpoint']['sha256'], compared_values=len(gaps),
                max_abs_native=gaps[worst], max_abs_mbb=1e3*gaps[worst], worst_key=worst,
                endpoint_max_mbb=1e3*max(endpoint[k] for k in priority.CONTEXTS),
                window_max_mbb=1e3*max(max(r[k] for k in priority.CONTEXTS) for r in fits),
                endpoint_current_mbb=1e3*endpoint['exact_current'],
                baseline_current_mbb=1e3*header['baseline']['exact_current'],
                checkpoint_fit4_bitwise=checkpoint, checkpoint_fit4_max_abs=difference, seconds=perf_counter() - start)


# --- tabular teacher ------------------------------------------------------------------------------------------

def restored_teacher(seed):
    """Teacher state (p, R, average, innovation) and clock of the certified D-tiny fit-32 checkpoint."""
    parent, _ = transition(seed)
    path = local_artifacts()[parent['checkpoint']['sha256']]
    with gzip.open(path, 'rb') as s:
        data = torch.load(s, weights_only=False)
    return tuple(x.copy() for x in data['state']), data['progress']['rounds'], parent


def regret_matching(regret, counts):
    """Observational only: the RM+ policy of the stored cumulative regrets, without the predicted term."""
    positive = np.maximum(regret, 0.)
    mass = positive.sum(1, keepdims=True)
    uniform = (np.arange(regret.shape[1])[None, :] < counts[:, None])/counts[:, None]
    return np.where(mass > 0, positive/np.where(mass > 0, mass, 1.), uniform)


def teacher_run(state, rounds, fits, alpha, proposal, backend, trace=None, every=32, dense=256):
    """Advance PDCFR+ in 17-round batches; before each batch admit (1-alpha) p + alpha q with q the exact
    current iterate ('current'), the exact realization average ('average'), or nothing ('none')."""
    counts = backend.counts
    exploit = backend.exploit
    per_round, round_ids, per_fit, fit_rounds, average = [], [], [], [], []
    for fit in range(1, fits + 1):
        pre = state[0].copy()
        row = dict(fit=fit, alpha=alpha, proposal=proposal)
        if proposal != 'none':
            q = pre.copy() if proposal == 'current' else policy(state[2], counts)
            candidate = (1 - alpha)*pre + alpha*q
            row.update(proposal_before=exploit(pre), proposal_after=exploit(candidate),
                       raw_proposal_exploit=exploit(q), admitted=True,
                       admission_tv=float((.5*np.abs(pre - candidate).sum(1)).mean()))
            state[0][:] = candidate
        previous = state[0].copy()
        for k in range(BATCH):
            previous = state[0].copy()
            backend.advance(state, rounds, rounds + 1)
            rounds += 1
            per_round.append(exploit(state[0]))
            round_ids.append(rounds)
        avg = exploit(policy(state[2], counts))
        per_fit.append(per_round[-1]); fit_rounds.append(rounds); average.append(avg)
        if trace is not None and (fit <= dense or fit % every == 0 or fit == fits):
            row.update(teacher_rounds=rounds, exact_current=per_round[-1], exact_average=avg,
                       period2_center=exploit(.5*(state[0] + previous)),
                       regret_matching=exploit(regret_matching(state[1], counts)))
            print(json.dumps(row, allow_nan=False), file=trace, flush=True)
    return dict(rounds=np.array(round_ids), current=1e3*np.array(per_round), fit_rounds=np.array(fit_rounds),
                fit_current=1e3*np.array(per_fit), fit_average=1e3*np.array(average))


def tabular(seed, fits, arms, out):
    backend = MaterializedBackend('lp3')
    base, rounds, parent = restored_teacher(seed)
    entry = dict(exact_current=backend.exploit(base[0]), exact_average=backend.exploit(policy(base[2], backend.counts)))
    gaps = {k: abs(v - parent[k]) for k, v in entry.items()}
    assert max(gaps.values()) <= 1e-12, gaps
    series, summary = {}, dict(seed=seed, entry_round=rounds, entry_mbb={k: 1e3*v for k, v in entry.items()},
                               entry_gap_native=gaps, arms={})
    for arm in arms:
        proposal, label = arm.split(':')
        alpha = ALPHAS[label]
        state = tuple(x.copy() for x in base)
        start = perf_counter()
        with (out/f'tabular-{proposal}-a{label}-{seed}.jsonl').open('w') as trace:
            result = teacher_run(state, rounds, fits, alpha, proposal, backend, trace)
        summary['arms'][arm] = dict(describe_series(result['rounds'], result['current'], result['fit_rounds'],
                                                    result['fit_current']),
                                    average_endpoint=float(result['fit_average'][-1]),
                                    average_maximum=float(result['fit_average'].max()),
                                    seconds=perf_counter() - start)
        series[f'{proposal}-a{label}-current'] = result['fit_current']
        series[f'{proposal}-a{label}-average'] = result['fit_average']
        series['fit_rounds'] = result['fit_rounds']
        print(json.dumps({arm: summary['arms'][arm]}), file=sys.stderr, flush=True)
    np.savez_compressed(out/f'tabular-series-{seed}.npz', **series)
    return summary


def cold(seed, horizon, out):
    """No admission from the B cold start; the recorded exact-teacher rounds (B/B3/B3R) are the parity points."""
    run, _ = priority.cfg_for(load(MATRIX)['games']['lp3']['B']['identity'], seed)
    state, backend = tuple(x.copy() for x in run.state), MaterializedBackend('lp3')
    recorded = {}
    for name in ('', '-extended', '-range', '-window'):
        for line in (PRIORITY/f'leduc-lp3{name}-{seed}.jsonl').read_text().splitlines():
            row = json.loads(line)
            if row.get('teacher_rounds') and row.get('recipe') != 'freeze' and 'exact_current' in row:
                recorded.setdefault(row['teacher_rounds'], (row['exact_current'], row['exact_average']))
    fits = horizon//BATCH
    start = perf_counter()
    result = teacher_run(state, 0, fits, 0., 'none', backend)
    index = {int(r): k for k, r in enumerate(result['fit_rounds'])}
    gaps = [max(abs(1e-3*result['fit_current'][index[r]] - c), abs(1e-3*result['fit_average'][index[r]] - a))
            for r, (c, a) in recorded.items() if r in index]
    np.savez_compressed(out/f'cold-series-{seed}.npz', fit_rounds=result['fit_rounds'],
                        current=result['fit_current'], average=result['fit_average'])
    return dict(seed=seed, recorded_points=len(gaps), max_gap_native=max(gaps),
                recorded_rounds=[min(recorded), max(recorded)],
                **describe_series(result['rounds'], result['current'], result['fit_rounds'], result['fit_current']),
                average_endpoint=float(result['fit_average'][-1]), seconds=perf_counter() - start)


# --- neural summaries ---------------------------------------------------------------------------------------

def summarize_neural(trace, recipe, gate=GATE_MBB, window=WINDOW):
    """Gate windows of a neural E trace (worst deployed context per fit) next to its exact teacher."""
    rows = [r for r in map(json.loads, trace.read_text().splitlines()) if r.get('fit') and r.get('recipe') == recipe]
    assert [r['fit'] for r in rows] == list(range(1, len(rows) + 1)), trace
    worst = np.array([1e3*max(r[k] for k in priority.CONTEXTS) for r in rows])
    current = np.array([1e3*r['exact_current'] for r in rows])
    longest, start = longest_below(worst, gate)
    done = first_window(worst, gate, window)
    above = np.nonzero(current >= gate)[0]
    teacher_done = first_window(current, gate, window)
    return dict(recipe=recipe, seed=rows[0]['seed'], alpha=rows[0]['alpha'], fits=len(rows),
                first_round=rows[0]['teacher_rounds'], last_round=rows[-1]['teacher_rounds'],
                first_window_end_fit=None if done is None else int(done + 1),
                first_window_max=None if done is None else float(worst[done - window + 1:done + 1].max()),
                longest_fits_below=int(longest), longest_start_fit=int(start + 1) if longest else None,
                endpoint=float(worst[-1]), last_window_max=float(worst[-window:].max()),
                contexts_endpoint={k: 1e3*rows[-1][k] for k in priority.CONTEXTS},
                teacher_last_fit_at_or_above=None if len(above) == 0 else int(above[-1] + 1),
                teacher_first_window_end_fit=None if teacher_done is None else int(teacher_done + 1),
                teacher_current_endpoint=float(current[-1]), teacher_average_endpoint=1e3*rows[-1]['exact_average'],
                admitted_fraction=float(np.mean([r['admitted'] for r in rows])),
                proposal_before_max=1e3*max(r['proposal_before'] for r in rows),
                admission_shift_max=1e3*max(abs(r['proposal_after'] - r['proposal_before']) for r in rows),
                raw_proposal_endpoint=1e3*rows[-1]['raw_proposal_exploit'],
                adam=rows[-1]['adam'], seconds=float(sum(r['elapsed_s'] for r in rows)),
                checkpoints={r['fit']: r['checkpoint'] for r in rows if r.get('checkpoint')})


# --- command line ---------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('parity', 'tabular', 'cold', 'neural', 'summary'))
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--fits', type=int, default=4)
    parser.add_argument('--alpha', choices=tuple(ALPHAS), default='4096')
    parser.add_argument('--recipe', default='E-current')
    parser.add_argument('--arms', nargs='+', default=('none:0', 'current:4096', 'current:256', 'current:16',
                                                      'average:4096', 'average:256', 'average:16'))
    parser.add_argument('--horizon', type=int, default=100_000)
    parser.add_argument('--keep', type=Path, help='keep neural checkpoints here (named by git blob sha)')
    parser.add_argument('--resume-trace', type=Path, help='neural: continue from the latest checkpointed row')
    parser.add_argument('--out', type=Path, default=ROOT/'results/calibration/lp3-e-current')
    args = parser.parse_args()
    seeded(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == 'parity':
        print(json.dumps(parity(args.seed), allow_nan=False))
    elif args.command == 'tabular':
        print(json.dumps(tabular(args.seed, args.fits, args.arms, args.out), allow_nan=False))
    elif args.command == 'cold':
        print(json.dumps(cold(args.seed, args.horizon, args.out), allow_nan=False))
    elif args.command == 'summary':
        print(json.dumps(summarize_neural(args.resume_trace, args.recipe), allow_nan=False))
    else:
        resume = None
        if args.resume_trace is not None:
            rows = [r for r in map(json.loads, args.resume_trace.read_text().splitlines())
                    if r.get('recipe') == args.recipe and r.get('fit') and r.get('checkpoint')]
            resume = max(rows, key=lambda r: r['fit'])
        run_experiment(args.seed, args.fits, args.recipe, ALPHAS[args.alpha], LocalBlobs(args.keep), capture=False,
                       resume=resume)


if __name__ == '__main__':
    main()
