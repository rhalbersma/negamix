"""Replay existing search policies against the pinned-root oracle. BSL-1.0."""

import argparse
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_negamix import cached_profile, certify, prefix, proposal, response_map
from generic_neural_cfr import readout
from generic_neural_tree import best_responses, policy
from negamix_throughput import LocalGame, LocalSearch
from pinned_root_oracle import PinnedOracle
from run_negamix_implicit import inputs, measure, write
from run_negamix_nested import GUARD, load, metric, summarize_slice


def score(oracle, p):
    begin = perf_counter()
    loss, solution = oracle.loss(p)
    return dict(loss_micro=loss*1e6, security=solution.value, root=p[oracle.rows].tolist(),
                oracle_seconds=perf_counter()-begin, lp_residual=solution.residual)


def result(oracle, p, initial=None, rounding=0.):
    br = best_responses(p, oracle.game.data)
    if initial is not None:
        assert np.all(br <= initial + rounding + 2e-13)
    root = score(oracle, p)
    root.update(exploit_micro=metric(br), br=br.tolist(),
                completion_gap_micro=max(0., root['security']+br[1-oracle.seat])*1e6)
    return root


def root(prior, game, d, n, algo):
    full = prefix(game, None, fast=True)
    layout = prefix(game, d, fast=True)
    _, average, _ = proposal(game, layout, prior, cached_profile(game, prior, full),
                             n, algo, True)
    deployed = prior.copy()
    for hero in (0, 1):
        model = response_map(game, layout, prior, hero, fast=True)
        deployed[model.rows] = certify(game, model, prior, average, intersect=True)[0][model.rows]
    return deployed


def warm(name, game, neutral):
    root(neutral, game, 2, 4, 'cfr+')
    LocalSearch(LocalGame(name), neutral, capacity=262144, scouting=True).run(2, 4, selective=True)


def controls(name, archive, key):
    for directory in ('refined', 'primary'):
        path = archive / directory / f'{name}-controls.json.gz'
        if not path.exists():
            continue
        for record in load(path)['training_followups']:
            if all(key[k] == record[k] for k in ('seed', 'optimizer', 'stage')):
                return dict(zip(('neural', 'tabular'), record['records'], strict=True))
    return {}


def run(name, folder, archive, stream):
    began = perf_counter()
    game = load_game(name)
    explicit_setup = perf_counter()-began
    oracle, oracle_setup = measure(lambda: PinnedOracle(game))
    warm(name, game, policy(np.zeros((len(game.counts), game.data[-1])), game.counts))
    for key, p in inputs(game, name, folder):
        if key['stage']=='frozen-final' and (key['seed']==43 or
                                            key['kind']=='current' and key['seed']!=0):
            continue
        prior = best_responses(p, game.data)
        base = result(oracle, p)
        write(stream, dict(**key, method='direct', depth=0, budget=0, phase=0,
                           seconds=key['row_inference_seconds'], oracle_setup=oracle_setup,
                           equilibrium=oracle.equilibrium.value, **base))
        for depth in (1, 2, 3, None):
            for effort in (1, 4, 16, 64):
                found, seconds = measure(lambda: root(p, game, depth, effort, key['optimizer']))
                record = result(oracle, found, prior)
                write(stream, dict(**key, method='pr30-root', phase=1, depth=depth, budget=effort,
                                   seconds=seconds+explicit_setup+key['neural_seconds'],
                                   **record))
        for method in ('root-implicit', 'nested', 'persistent', 'selective'):
            local, setup = measure(lambda: LocalGame(name))
            s, elapsed = measure(lambda: LocalSearch(
                local, p, optimizer=key['optimizer'], capacity=262144,
                scouting=method=='selective', trace_limit=1024))
            elapsed += setup+key['neural_seconds']
            operations = (4, 4, 8) if method=='persistent' else (4,)
            for phase, effort in enumerate(operations, 1):
                edges = local.generated_edges
                found, seconds = measure(lambda: s.run(2, effort, nested=method!='root-implicit',
                                                      selective=method=='selective'))
                elapsed += seconds
                record = result(oracle, found, prior, s.ledger)
                write(stream, dict(**key, method=method, phase=phase, depth=2, budget=effort,
                                   seconds=elapsed, edges=local.generated_edges-edges,
                                   **summarize_slice(list(s.log)), **record))
                s.log.clear()
        if key['stage'] != 'frozen-final':
            continue
        algo, seed, kind = key['optimizer'], key['seed'], key['kind']
        path = folder / f'{name}-{algo}-tabular-s{seed}.npz'
        if path.exists():
            archive_run = next((r for r in load(folder/f'{name}-raw.json.gz')
                                if not r['neural'] and r['optimizer']==algo and r['seed']==seed), None)
            with np.load(path, allow_pickle=False) as cp:
                memory = cp['average' if kind=='average' else 'regret']
                tab = readout(game, memory, None, False, GUARD)
                saved_step = int(cp['step'])
            if archive_run is not None:
                saved = next(r for r in archive_run['records'] if r['step']==saved_step)
                write(stream, dict(**key, method='archived-tabular', phase=0, depth=None,
                                   budget=saved_step, seconds=saved['train_seconds'],
                                   **result(oracle, tab)))
        for method, records in controls(name, archive, key).items():
            for record in records:
                write(stream, dict(**key, method=f'archived-further-{method}', phase=0,
                                   depth=None, budget=record['step']-key['step'],
                                   seconds=record['train_seconds'], loss_micro=None,
                                   exploit_micro=record[f'{kind}_micro']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=(*GAMES_ORDER, 'all'), required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--controls', type=Path,
                        default=Path('results/generic-search-liftoff'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in GAMES_ORDER if args.game=='all' else (args.game,):
        with gzip.open(args.output/f'{name}.jsonl.gz', 'wt') as stream:
            run(name, args.inputs, args.controls, stream)
        print(name, flush=True)


if __name__ == '__main__':
    main()

