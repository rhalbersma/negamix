# SPDX-License-Identifier: BSL-1.0
"""Import pinned G0/G1 evidence and check game descriptors against current adapters."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from calibration_state import GAMES, component, dependencies, digest, identifier, write

BASE = 'f94731b1b58f8408cfb19f98d62aa703f5d5debc'
NATIVE = 'f09a5cd8851968272f5a7271f7f1d73f42418831'
MIA = '7af504e5de7a2b0cffc2aee02a1d35c9243eebc4'
G2 = 'ff5799b5b0c279effe22d5de87d896dc01383068'
HISTORY = {
    91: NATIVE, 93: MIA,
    94: 'fb06d5706707ed91381b796c920cbfde313449b7',
    96: 'd12cd784e7d84fc93e73693675daacf6fc4072b3',
    97: G2,
    101: '9498db47081661b6d60291fa302ad84e85b25fe4',
    102: 'd36c5d0496ba8e8a7b669e147f70e2215b41522d',
    103: BASE,
    104: '10eac0a71030521668000b6a08fa6b6a7c641',
}
MATRIX = set(GAMES[:3])
GAME_FILES = ('generic_neural_tree', 'generic_leduc_games', 'matrix_ladder', 'kuhn_ladder',
              'kuhn13_uniform', 'standard_leduc_spectral', 'standard_neural_capacity', 'neural_only',
              'negamix_rules', 'negamix_implicit', 'belief_bootstrap_game', 'ld6', 'ld6_benchmark',
              'ld6_public', 'four_quadrant_cfr')
STRATEGIC_FILES = ('cfr_optimizer', 'pinned_root_oracle', 'leduc_rank_reference', 'ld6_reference')


def files(names):
    return [f'training/{name}.py' for name in names]


def source(repo, path, commit=BASE):
    return subprocess.check_output(['git', '-C', str(repo), 'show', f'{commit}:{path}'])


def archived(repo, path, commit=BASE):
    return json.loads(source(repo, path, commit))


def rows(repo, path, commit=BASE):
    return [json.loads(line) for line in source(repo, path, commit).splitlines()]


def descriptor(name):
    from belief_bootstrap_game import Benchmark
    from four_quadrant_cfr import parity
    from generic_neural_tree import forward
    from ld6_benchmark import LD6Benchmark
    from nnue_loop import Targets

    g = LD6Benchmark() if name == 'ld6' else Benchmark(name)
    game = g.game
    edges, owners, info, chance, payoff = g.tree[:5]
    legal = np.arange(g.width) < game.counts[:, None]
    p = legal / legal.sum(1, keepdims=True)
    t = Targets(g, p)
    terminals = owners == -1
    np.testing.assert_allclose(t.joint[t.possible].sum((1, 2)), 1., atol=3e-13)
    halls, obs, a, b = g.histories.T
    reach = forward(p, g.tree)
    np.testing.assert_allclose((chance[terminals]*reach[terminals].prod(1)).sum(), 1., atol=2e-13)
    exact = g.inputs(p)
    if not g.matrix:
        np.testing.assert_allclose(reach[halls], np.stack((exact[obs, 0, a], exact[obs, 1, b]), axis=1),
                                   atol=1e-14)
        weighting = np.zeros_like(g.chance)
        np.add.at(weighting, (obs, a, b), chance[halls]*reach[halls, 0]*reach[halls, 1])
        np.testing.assert_allclose(t.joint[t.possible],
                                   (weighting/weighting.sum((1,2),keepdims=True))[t.possible], atol=2e-13)
    depths = np.zeros(len(owners), dtype=int)
    max_branch = np.count_nonzero(edges >= 0, axis=1)
    for h, row in enumerate(edges):
        depths[row[:max_branch[h]]] = depths[h]+1
    result = dict(public_states=len(g.seat), infosets=len(game.counts), histories=len(owners),
                  sequences=[int(1+game.counts[game.seats==s].sum()) for s in (0,1)],
                  types_by_seat=t.type_mask.sum(-1).max(0).tolist(),
                  maximum_depth=int(depths.max()), maximum_public_depth=int(g.depth.max()),
                  max_branch=int(max_branch.max()), max_strategic_actions=g.width,
                  chance_nodes=int((owners==-2).sum()), terminal_utilities=[float(payoff.min()),float(payoff.max())],
                  topology_bytes=sum(a.nbytes for a in g.tree if isinstance(a,np.ndarray)),
                  information_reveal=('simultaneous hidden action' if g.matrix else
                                      'private deal and public board' if name.startswith('lp') else
                                      'successive private rolls' if name == 'ld6' else 'private deal'))
    differential = parity(name, 'pdcfr+', 1) if name not in ('lp13','ld6') else None
    if differential:
        check = differential['checks'][-1]
        if max(check['max_errors'].values()) > 1e-12:
            raise ValueError(f'{name} topology parity failed')
        np.testing.assert_allclose(check['seat_values_q1'], check['seat_values_q2'], atol=1e-12)
    return result, differential


def strategic(name, repo, native):
    if name == 'mia':
        records = rows(repo, 'results/mia-autonomous/tabular.jsonl', G2)
        final = {f"{r['method']}/{r['schedule']}": r for r in records}
        selected = final['bottom-up/bh']
        return dict(value=0.2224503725673593, payoff_unit='cash', units_per_milli=.0005,
                    selected='bottom-up/bh', average=selected['average_exploit'], schedules=final,
                    independent='occupation LP and rational whole-game best response',
                    sources=[MIA,G2])
    if name in MATRIX:
        from matrix_ladder import GAMES as PAYOFFS
        matrix = PAYOFFS[name]
        p = np.array([1.,3.,3.])/7 if name == 'perturbed' else np.full(len(matrix), 1./len(matrix))
        lower, upper = float((p@matrix).min()), float((matrix@p).max())
        if upper-lower > 1e-14:
            raise ValueError(f'{name} fallback equilibrium is invalid')
        equilibrium = dict(value=(lower+upper)/2, lower=lower, upper=upper, profile=[p.tolist()]*2)
    elif name == 'ld6':
        ref = archived(repo,'results/ld6-four-quadrant/verification.json')
        equilibrium = dict(value=ref['reference']['lp_values'][0], **ref['best_response_agreement']['lp'])
    else:
        directory = 'results/leduc-ranks/'+name
        ref = archived(repo, f'{directory}/reference.json')
        equilibrium = ref['lp']
        if name == 'lp13':
            ends = {method: trace[-1] for method,trace in ref['traces'].items()}
            return dict(equilibrium=equilibrium, selected='pdcfr+', average=ends['pdcfr+']['average'],
                        units_per_milli=.001, schedules=ends, sources=[BASE],
                        missing_schedules=['dcfr+','h','b','bh'])
    label = 'leduc' if name == 'lp3' else name
    final = {r['schedule']:r for r in native if r['game']==label and r['topology']=='materialized'}
    return dict(equilibrium=equilibrium, selected='pdcfr+', average=final['pdcfr+']['average_exploit'],
                units_per_milli=.001, schedules=final, sources=[NATIVE,BASE])


def audit(args):
    from nnue_capacity_ladder import frozen_teacher

    result = dict(schema=1, historical_refs=HISTORY, games={})
    native = rows(args.repo,'results/native-b-bh/benchmark.jsonl',NATIVE)
    for name in GAMES:
        game_dir = args.output/'evidence'/name
        if name == 'mia':
            parity = rows(args.repo,'results/mia-autonomous/native-parity.jsonl',G2)
            if any(row['independent_interval_error_bb'] != 0 for row in parity):
                raise ValueError('Mia native occupation certificate changed')
            desc = dict(public_turn_entries=61, infosets=3906, roller_rows=2583, receiver_rows=1323,
                        private_dice_types=21, legal_roller_edges=29085, legal_receiver_edges=2523,
                        payoff_nnz_total=111933, representation='occupation DAG',
                        information_reveal='private dice; public increasing claim and throws used')
            game_deps = files(('mia','mia_autonomous'))
        else:
            desc, parity = descriptor(name)
            if name == 'lp13':
                parity = archived(args.repo,'results/leduc-ranks/lp13/procedural-parity.json')
            elif name == 'ld6':
                parity = archived(args.repo,'results/ld6-four-quadrant/parity-pdcfr+/parity.json')
            game_deps = files(GAME_FILES)
        g0_path = game_dir/'game.json'
        write(g0_path, dict(descriptors=desc, numerical_parity=parity,
                            provenance=[MIA,G2] if name=='mia' else [BASE,NATIVE]))
        g0 = dict(status='Certified', artifacts=[component(g0_path,args.output)],
                  dependencies=dependencies(args.root,game_deps),
                  scope='reduced occupation DAG' if name=='mia' else 'exhaustive float64 adapter')
        ref = strategic(name,args.repo,native)
        if name != 'mia':
            path = ('results/ld6-four-quadrant/q1-pdcfr+/1e-6.npz' if name=='ld6' else
                    'results/leduc-ranks/lp13/equilibrium.npz' if name=='lp13' else
                    f"results/four-quadrant-convergence/q1/{'leduc' if name=='lp3' else name}/first-micro.pt.gz")
            teacher = args.teacher_root/path
            if digest(teacher) != __import__('hashlib').sha256(source(args.repo,path)).hexdigest():
                raise ValueError(f'{name} teacher differs from the frozen source')
            ref['teacher'] = component(teacher,args.teacher_root)
            # Exercise the existing loader and compare the actual profile used in Phase A.
            state, _, _ = frozen_teacher(args.teacher_root,'leduc' if name=='lp3' else name,
                                          teacher if name=='lp13' else None)
            from four_quadrant_cfr import materialized, exploit
            from generic_neural_tree import policy
            tree = materialized(name)
            ref['teacher_exploitability'] = exploit(policy(state[2],tree.counts),tree.data)
            if ref['teacher_exploitability'] >= ref['units_per_milli']:
                raise ValueError(f'{name} frozen teacher has not passed the threshold')
        g1_path = game_dir/'reference.json'
        write(g1_path,ref)
        g1 = dict(status='Certified' if ref['average'] < ref['units_per_milli'] else 'Failed gate',
                  artifacts=[component(g1_path,args.output)], dependencies=dependencies(args.root,
                  game_deps if name=='mia' else game_deps+files(STRATEGIC_FILES)), parent=identifier(g0),
                  selected=ref['selected'], average=ref['average'], threshold=ref['units_per_milli'])
        result['games'][name] = dict(G0=g0,G1=g1)
        print(name,g0['status'],g1['status'],flush=True)
    write(args.output/'catalog.json',result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--teacher-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args())


if __name__ == '__main__':
    main()
