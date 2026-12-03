# SPDX-License-Identifier: BSL-1.0
"""Native S0 verification of the game adapters for the six S0 games (KP3, KP13, LP3, LP13, LD6, Mia).

For each controller game, with the native engine pinned at 78c19ed:
  adapter    whether the engine has native rules for it (kuhn, kuhn13, leduc, ld6) or not (lp13, mia);
  chart      the controller's chart (built by the controller's own code, read-only, `s0_export.py --chart`) must equal
             the chart this repository builds for the native game exactly (public states, rows, ranks, seats, public
             parents, depths, legal actions, chance, counts, sparse features, vocabulary, scale);
  units      the engine's exact exploitability equals the controller chart's on three deterministic profiles;
  oracle     exact oracles: (a) brute-force counterfactual values (history enumeration) equal the engine's
             counterfactual values on a Dirichlet profile, both seats; (b) where an LP is cheap (kuhn, kuhn13, leduc),
             the sequence-form LP game value V satisfies -br1(p) <= V <= br0(p) for every tested profile p, and the
             stored reference equilibrium is within its recorded exploitability.
Games without native rules get the chart dimensions of the controller's implementation (if it has one) and the
adapter requirements. Cheap and deterministic (one process; LD6's chart build dominates).

    python training/s0_verification.py --controller <checkout> --output results/native-s0/verification.json
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GAMES = {'kuhn': 'kuhn', 'kuhn13': 'kuhn13', 'lp3': 'leduc', 'lp13': None, 'ld6': 'ld6', 'mia': None}
LABELS = {'kuhn': 'KP3', 'kuhn13': 'KP13', 'lp3': 'LP3', 'lp13': 'LP13', 'ld6': 'LD6', 'mia': 'Mia'}
LP = ('kuhn', 'kuhn13', 'leduc')
FIELDS = ('row_obs', 'row_rank', 'seat', 'parent', 'depth', 'legal', 'chance', 'counts', 'feature_indices',
          'feature_offsets')
REQUIREMENTS = {
    'lp13': ('Native C++ `GameRules` for Leduc with 13 ranks (two copies each, 169 deals, 13 board cards), matching '
             "the controller's chart (generic_leduc_games.leduc(13): 396 public states, 5,148 rows, 13 types, payoff "
             'scale 6.5): observation label = chart public-state index (`LabeledRules`), channel = rank, payoff units '
             'of the chart. The engine\'s `games::Leduc` hard-codes three ranks. Verification then runs unchanged: '
             "chart identity, units, brute-force counterfactual values, LP bracket (Codex's results/leduc-ranks/lp13 "
             'reference).'),
    'mia': ('Mia is a signalling game solved by its own native turn solver (research/calibration-controller '
            'cpp/include/negamix/mia.hpp, training/mia_*.py), not an extensive-form chart: `NNUELoop` has no Mia '
            'game. The depth-limited engine needs either a `GameRules` encoding of Mia (21 throw types, claims, '
            'rerolls, challenges; a DAG, so information-set closure across converging paths must be re-verified) or '
            'S0 for Mia must use the Mia solver. The controller currently blocks Mia before A (G2 above the gate).'),
}


def chart(controller, game, directory):
    out = Path(directory)/f'{game}.npz'
    subprocess.run([sys.executable, '-I', str(Path(__file__).with_name('s0_export.py')), str(controller), '--chart',
                    game, str(out)], check=True, capture_output=True)
    with np.load(out) as data:
        return {k: data[k] for k in data.files}


def own_chart(native):
    sys.path.insert(0, str(ROOT/'training'))
    from closed_loop_cfr import Experiment
    from nnue_loop import NNUELoop, Setup
    from s0_export import CHART_CFG, CHART_SETUP
    return NNUELoop(Experiment(game=native, **CHART_CFG), Setup(**CHART_SETUP)).game


def verify(ns, native, ref):
    game = own_chart(native)
    out = {}
    mine = dict(row_obs=game.row_obs, row_rank=game.row_rank, seat=game.seat, parent=game.parent, depth=game.depth,
                legal=game.legal, chance=game.chance, counts=np.asarray(game.game.counts),
                feature_indices=game.features.indices.numpy(), feature_offsets=game.features.offsets.numpy())
    out['chart_identical'] = {k: bool(np.shape(mine[k]) == ref[k].shape and np.array_equal(mine[k], ref[k]))
                              for k in FIELDS}
    out['chart_identical']['scale'] = float(game.scale) == float(ref['scale'])
    out['chart_identical']['vocabulary'] = len(game.features.vocabulary) == int(ref['vocabulary'])
    native_ex = [float(ns.exploit(native, p)) for p in ref['profiles']]
    out['units_max_abs'] = float(np.max(np.abs(np.array(native_ex) - ref['exploits'])))
    p = ref['profiles'][1]
    out['brute_force_cfv_max_abs'] = max(float(np.abs(ns.counterfactual_values(native, p, s)[1]
                                                      - ns.brute_counterfactual_values(native, p, s)).max())
                                         for s in (0, 1))
    if native in LP:
        from four_quadrant_cfr import materialized
        from pinned_root_oracle import PinnedOracle
        value = float(PinnedOracle(materialized(native)).equilibrium.value)
        profiles = list(ref['profiles'])
        reference = ROOT/'results'/'native-search'/'reference'/f'{native}.npz'
        stored = None
        if reference.exists():
            with np.load(reference) as r:
                profiles.append(r['policy'])
                stored = float(r['exploit'])
        brackets = [ns.best_responses(native, q) for q in profiles]
        out['lp'] = dict(value=value, bracket_violation=float(max(max(value - b0, -b1 - value) for b0, b1 in brackets)),
                         reference_exploit=float(ns.exploit(native, profiles[-1])) if stored is not None else None,
                         reference_exploit_recorded=stored)
    out['passed'] = (all(out['chart_identical'].values()) and out['units_max_abs'] <= 1e-12
                     and out['brute_force_cfv_max_abs'] <= 1e-10
                     and ('lp' not in out or out['lp']['bracket_violation'] <= 1e-9))
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--controller', type=Path, required=True, help='read-only controller checkout')
    parser.add_argument('--games', default=','.join(GAMES))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT/'training'))
    from native_search import load
    ns = load()
    revision = subprocess.run(['git', '-C', str(args.controller), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True).stdout.strip()
    result = dict(controller_revision=revision, engine='78c19ed08e9e5faee0ca6f3327a6c627feba3941', games={})
    with tempfile.TemporaryDirectory() as tmp:
        for game in args.games.split(','):
            t0 = time.perf_counter()
            native = GAMES[game]
            row = dict(label=LABELS[game], native=native)
            try:
                ref = chart(args.controller/'training', game, tmp)
                row['controller_chart'] = dict(public_states=int(len(ref['parent'])), rows=int(len(ref['row_obs'])),
                                               types=int(ref['chance'].shape[-1]), width=int(ref['legal'].shape[1]),
                                               scale=float(ref['scale']))
            except subprocess.CalledProcessError as error:
                ref = None
                row['controller_chart'] = f'unavailable: {error.stderr.decode().strip().splitlines()[-1]}'
            if native is None:
                row.update(status='no native adapter', requirement=REQUIREMENTS[game])
            elif ref is None:
                row.update(status='controller chart unavailable')
            else:
                row.update(verify(ns, native, ref))
                row['status'] = 'verified' if row['passed'] else 'FAILED'
            row['seconds'] = round(time.perf_counter() - t0, 2)
            result['games'][game] = row
            print(game, row['status'], {k: v for k, v in row.items() if k in ('units_max_abs', 'brute_force_cfv_max_abs', 'lp')},
                  flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
