# SPDX-License-Identifier: BSL-1.0
"""Mia: the native turn rules (cpp-ext MiaTurn, perfect recall) against the controller's reduced Mia (read-only).

Two processes, never sharing imports:
  theirs  `python -I mia_parity.py --side theirs CONTROLLER OUT.npz`: the controller's training/mia.py only. Its LP
          equilibrium (one local LP per turn state, backward over the DAG) and a perturbed profile (equilibrium mixed
          with uniform, 0.3, deterministic); per profile: the reduced roller/receiver strategies of every turn state,
          the per-state best-response interval (best_sender against continuation(lower), best_receiver against
          continuation(upper)), the per-state profile values (`profile_values`) and the START interval.
  ours    `interval` / `values`: the same assembly over the turn DAG with the native engine. Each turn is the
          extensive-form MiaTurn (perfect recall) with the controller's continuation convention; the reduced profile is
          mapped to it (the roller's row at throw j and rolls (x_0 .. x_j) plays the reduced row (j, x_j); the
          receiver's row (j, m) challenges with d[j, m]); the engine's exact best responses give upper = br_0 (roller
          against the fixed receiver) and lower = -br_1 (roller against a best-responding receiver), and its seat values
          give the profile value.

    python training/mia_parity.py --controller <checkout> [--output results/native-s0/mia-parity.json]
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOP = 20
START = (-1, 3)


def states():
    """The controller's backward order over turn states (mia.states)."""
    return [(c, n) for c in reversed(range(TOP)) for n in range(1, 4)] + [START]


def continuation(previous, throws, values):
    """mia.Turn.continuation: row j, claim slot m: minus the next turn's value to its roller; 0 for the top claim."""
    first = previous + 1
    return np.array([[-values[m, j] for m in range(first, TOP)] + [0.] for j in range(1, throws + 1)])


def theirs(controller, output):
    sys.path.insert(0, str(Path(controller)/'training'))
    import mia
    if tuple(mia.states()) != tuple(states()):
        raise ValueError('turn-state order differs')
    _, eq, _ = mia.equilibrium()
    profiles = {'equilibrium': eq, 'perturbed': {}}
    for key, (p, d) in eq.items():
        n, k = key[1], TOP - key[0]
        legal = np.ones_like(p)
        legal[n - 1, :, k] = 0.
        uniform = legal/legal.sum(-1, keepdims=True)
        profiles['perturbed'][key] = (.7*p + .3*uniform, .7*d + .3*.5)
        profiles['perturbed'][key][1][:, -1] = 1.
    out = {}
    for name, profile in profiles.items():
        lower, upper = {}, {}
        for key in mia.states():
            turn = mia.Turn(*key)
            p, d = profile[key]
            upper[key] = mia.best_sender(turn, d, turn.continuation(lower), mia.PROBABILITIES)
            lower[key] = mia.best_receiver(turn, p, turn.continuation(upper), mia.PROBABILITIES)
            out[f'{name}/{key[0]}/{key[1]}/sender'] = p
            out[f'{name}/{key[0]}/{key[1]}/receiver'] = d
        values = mia.profile_values(profile)
        out[f'{name}/upper'] = np.array([upper[k] for k in mia.states()])
        out[f'{name}/lower'] = np.array([lower[k] for k in mia.states()])
        out[f'{name}/values'] = np.array([values[k] for k in mia.states()])
        out[f'{name}/start'] = np.array(mia.best_response_interval(profile))
    out['probabilities'] = mia.PROBABILITIES
    out['challenge/-1'] = mia.Turn(-1, 1).challenge()
    np.savez_compressed(output, **out)


def ext():
    sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
    import negamix_ext_cpp
    return negamix_ext_cpp


def tree_policy(game, sender, receiver, claims):
    """Map a reduced (sender, receiver) pair onto the perfect-recall turn's rows."""
    info = game.info()
    paths = info['paths']
    p = np.zeros((len(info['counts']), info['width']))
    for row, ((obs, channel), seat, count) in enumerate(zip(info['groups'], info['seats'], info['counts'])):
        path = paths[obs]
        j = sum(1 for symbol in path if symbol == claims)          # rerolls before this decision
        if seat == 0:
            x = int(channel - sum(21**(i + 1) for i in range(j))) % 21
            p[row, :count] = sender[j, x, :count]
        else:
            m = path[-1]
            p[row, :count] = [receiver[j, m], 1. - receiver[j, m]][:count]
    return p


def interval(profile, module=None):
    """Native per-state (upper, lower, value) over the DAG for a reduced profile {key: (sender, receiver)}."""
    module = module or ext()
    lower, upper, value = {}, {}, {}
    for key in states():
        c, n = key
        sender, receiver = profile[key]
        k = TOP - c
        up = module.mia_turn(c, n, np.ascontiguousarray(continuation(c, n, lower)))
        lo = module.mia_turn(c, n, np.ascontiguousarray(continuation(c, n, upper)))
        on = module.mia_turn(c, n, np.ascontiguousarray(continuation(c, n, value)))
        upper[key] = float(up.best_responses(tree_policy(up, sender, receiver, k))[0])
        lower[key] = float(-lo.best_responses(tree_policy(lo, sender, receiver, k))[1])
        value[key] = float(on.seat_values(tree_policy(on, sender, receiver, k), 0)[0])
    return lower, upper, value


def normalize(average, counts):
    p = np.zeros_like(average)
    for i, c in enumerate(counts):
        z = average[i, :c].sum()
        p[i, :c] = average[i, :c]/z if z > 0 else 1./c
    return p


def native_equilibrium(iterations, module=None):
    """Exact, certified backward induction with the native engine alone: every turn state, in the DAG's backward order,
    is solved by PDCFR+ (`iterations` rounds, materialized, fresh state) against the continuation of the solved values
    so far; the resulting perfect-recall profile is then bracketed by the global best-response interval over the DAG
    (upper: the roller best-responds everywhere against continuation(lower); lower: the receiver does, against
    continuation(upper)). The game value lies in [lower(START), upper(START)] whatever the iteration count."""
    module = module or ext()
    value, policy = {}, {}
    for key in states():
        c, n = key
        game = module.mia_turn(c, n, np.ascontiguousarray(continuation(c, n, value)))
        info = game.info()
        rows, w = len(info['counts']), info['width']
        state = [np.zeros((rows, w)) for _ in range(4)]
        for i, k in enumerate(info['counts']):
            state[0][i, :k] = 1./k
        game.advance(*state, 0, iterations, 'pdcfr+')
        policy[key] = normalize(state[2], info['counts'])
        value[key] = float(game.seat_values(policy[key], 0)[0])
    lower, upper = {}, {}
    for key in states():
        c, n = key
        upper[key] = float(module.mia_turn(c, n, np.ascontiguousarray(continuation(c, n, lower))).best_responses(policy[key])[0])
        lower[key] = float(-module.mia_turn(c, n, np.ascontiguousarray(continuation(c, n, upper))).best_responses(policy[key])[1])
    return dict(value=value[START], lower=lower[START], upper=upper[START], iterations=iterations,
                values=value, policies=policy)


def compare(data):
    module = ext()
    report = {}
    for name in ('equilibrium', 'perturbed'):
        profile = {key: (data[f'{name}/{key[0]}/{key[1]}/sender'], data[f'{name}/{key[0]}/{key[1]}/receiver'])
                   for key in states()}
        lower, upper, value = interval(profile, module)
        keys = states()
        report[name] = dict(
            upper_max_abs=float(np.abs(np.array([upper[k] for k in keys]) - data[f'{name}/upper']).max()),
            lower_max_abs=float(np.abs(np.array([lower[k] for k in keys]) - data[f'{name}/lower']).max()),
            value_max_abs=float(np.abs(np.array([value[k] for k in keys]) - data[f'{name}/values']).max()),
            start_native=[lower[START], upper[START]], start_controller=data[f'{name}/start'].tolist())
    return report


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--side':
        theirs(sys.argv[3], sys.argv[4])
        return
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--controller', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/'theirs.npz'
        subprocess.run([sys.executable, '-I', str(Path(__file__).resolve()), '--side', 'theirs', str(args.controller),
                        str(out)], check=True)
        with np.load(out) as data:
            report = compare({k: data[k] for k in data.files})
    revision = subprocess.run(['git', '-C', str(args.controller), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True).stdout.strip()
    native = [{k: v for k, v in native_equilibrium(t).items() if k not in ('values', 'policies')} for t in (64, 256)]          # 1024 rounds: [0.2224243, 0.2224892] (142 s)
    result = dict(controller_revision=revision, core='78c19ed08e9e5faee0ca6f3327a6c627feba3941', profiles=report,
                  native_equilibrium=native)
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
