# SPDX-License-Identifier: BSL-1.0
"""Fixed depth public correction for the frozen objective-isolation assemblies."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark, values
from generic_neural_tree import evaluate, forward
from ld6_benchmark import LD6Benchmark
from nnue_loop import Setup, deployed_policy, snapshot_targets
from nnue_objective_study import ARCHIVES, LADDER, SOG_ARMS, SubsetFitter, archive, diagnostics, emit, model_for, teacher
from recursive_depth import DepthProblem, RecursiveCFR


class ArrayAdapter:
    """Expose the existing exact benchmark histories to #67's balanced solver."""

    root = 0

    def __init__(self, game):
        self.game = game
        self.children, self.owners, self.indices, self.chances, self.payoffs, self.seq = game.tree[:6]
        self.counts, self.seats, self.width = game.game.counts, game.game.seats, game.width
        self.parents = game.tree[7]
        self.cards = np.zeros((len(self.owners), 2), dtype=np.int64)
        self.cards[game.histories[:, 0]] = game.histories[:, 2:]
        self.occurrences = np.bincount(self.indices[self.indices >= 0], minlength=len(self.counts))

    def actor(self, h):
        return self.owners[h]

    def public_key(self, h):
        return int(self.game.row_obs[self.indices[h]])

    @staticmethod
    def history_key(h):
        return h

    def chance(self, h):
        return self.chances[h]

    def sequences(self, h):
        return tuple(tuple(row) for row in self.seq[:, h])

    def entry_type(self, h, seat):
        return int(self.cards[h, seat]), tuple(self.seq[seat, h])

    def payoff(self, h):
        return self.payoffs[h]

    def edges(self, h):
        row = self.children[h]
        return row[:np.searchsorted(row < 0, True)]

    @staticmethod
    def child(h, a, edge):
        return int(edge)

    def info(self, h):
        return self.indices[h]


class FrozenBoundary:
    """Fixed suffix policy. Learned leaves read the exact current search ranges."""

    def __init__(self, problem, blueprint, model, target):
        self.problem, self.neural = problem, model
        self.game, self.target = problem.adapter.game, target
        history_values = values(blueprint, self.game.tree)
        self.profile = {k: history_values[roots] for k, roots in problem.roots.items()}
        self.setup_visits = len(history_values)
        self.ids = torch.tensor(list(problem.roots), dtype=torch.long)
        self.features = self.game.features.subset(self.ids.numpy())
        self.inference_seconds = 0.
        self.range_seconds = 0.
        self.forward_calls = 0

    def messages(self, strategy, seat, work):
        if self.neural is None:
            return self.profile
        start = perf_counter()
        game, ids, t = self.game, self.ids, self.target
        reach = game.inputs(strategy)[ids.numpy()]*t['type_mask'][ids].numpy()
        mass = reach.sum(axis=-1, keepdims=True)
        ranges = torch.from_numpy(np.divide(reach, mass, out=np.zeros_like(reach), where=mass > 0.))
        c = t['compatibility']
        c = tuple(x[ids] for x in c) if isinstance(c, tuple) else c[ids]
        self.range_seconds += perf_counter()-start
        start = perf_counter()
        with torch.no_grad():
            out = self.neural(self.features, c, t['type_mask'][ids], t['legal'][ids], ranges, need_joint=False)
        self.inference_seconds += perf_counter()-start
        self.forward_calls += 1
        result = {}
        for i, (k, roots) in enumerate(self.problem.roots.items()):
            # Exact suffix for unreachable public contexts. Typed conditional
            # values elsewhere use counterfactual, rather than actual own reach.
            if out['impossible'][i]:
                work.neural_unsupported += 1
                result[k] = self.profile[k]
            else:
                ranks = self.problem.adapter.cards[roots, seat]
                result[k] = (1-2*seat)*game.scale*out['values'][i, seat, ranks].numpy()
            work.messages += 1
        return result

    @staticmethod
    def stitch(strategy, work):
        return strategy.copy()


def models(args, game, sigma, seed):
    learned, horizons, replay = {}, {}, {}
    for arm in SOG_ARMS if args.sog else ('B', 'P', 'V', 'BPV'):
        path = args.checkpoints/f'{game.name}-{seed}-{arm}.pt'
        if not path.exists() and args.reduction == 'public_sum' and game.matrix:
            path = args.checkpoints.parent/'mean'/path.name
        if path.exists():
            saved = torch.load(path, weights_only=True)
            model = model_for(game, seed)
            model.load_state_dict(saved['model'])
            learned[arm], horizons[arm] = model, saved['fit']
            if 'archive_prefix_replay_abs_error' in saved:
                replay[arm] = saved['archive_prefix_replay_abs_error']
        elif args.reduction == 'mean' and game.name in ('kuhn13', 'leduc') and arm in ARCHIVES:
            model, prefix, horizon, _ = archive(args.root, game, sigma, arm, seed, args.fits)
            if args.sog and horizon != args.fits:
                # The archive has the matched trace but only end-of-run weights.
                # Replay the prefix solely to obtain its missing search inputs.
                setup = Setup('A')
                target = snapshot_targets(game, sigma, setup=setup).tensors(game)
                model = model_for(game, seed)
                fitter = SubsetFitter(game, model, setup, arm)
                for k in range(1, args.fits+1):
                    fitter.fit(target, k*17, 128)
                direct, _ = deployed_policy(game, model, 'snapshot', target['ranges'])
                expected = prefix[-1].get('deployed_snapshot', prefix[-1].get('deployed_exact'))
                error = abs(game.exploit(direct)-expected)
                # Retain this difference. The archived training curve stays
                # authoritative, while search needs the actual replayed weights.
                horizon = args.fits
                replay[arm] = error
                torch.save(dict(model=model.state_dict(), seed=seed, fit=horizon, arm=arm,
                                archive_prefix_replay_abs_error=error), path)
            learned[arm], horizons[arm] = model, horizon
        else:
            raise FileNotFoundError(path)
    return learned, horizons, replay


@torch.no_grad()
def blueprint(game, source, tensors, explicit=False):
    strategy = source['P']
    if explicit:
        return deployed_policy(game, strategy, 'own')[0], len(game.levels)
    belief = source['B']
    if belief is strategy:
        p, _ = deployed_policy(game, strategy, 'learned')
        return p, 1
    ranges = belief(game.features, tensors['compatibility'], tensors['type_mask'],
                    tensors['legal'], need_joint=False)['learned_ranges']
    p, _ = deployed_policy(game, strategy, 'snapshot', ranges)
    return p, 2


def exact_cut_parity(game, problem, sigma, tensors):
    boundary = FrozenBoundary(problem, sigma, None, tensors)
    solver = RecursiveCFR(problem, boundary, sigma)
    reach = forward(sigma, game.tree)
    result = []
    for seat in (0, 1):
        _, q = solver.seat_backup(seat, sigma)
        exact, _ = evaluate(sigma, reach, game.tree, seat)
        active = problem.active & (game.game.seats == seat)
        difference = np.max(np.abs(q[active]-exact[active]), initial=0.)
        np.testing.assert_allclose(q[active], exact[active], rtol=0., atol=3e-13)
        result.append(float(difference))
    return result


def run(args, game, stream):
    sigma, _ = teacher(args.root, game)
    setup = Setup('A', belief_input='factors' if getattr(game, 'independent_chance', False) else 'joint')
    target = snapshot_targets(game, sigma, setup=setup)
    t = target.tensors(game)
    if args.timing_only or args.diagnostics_only:
        for seed in args.seeds:
            learned, fit, replay = models(args, game, sigma, seed)
            for label, src in ((arm, dict.fromkeys('BPV', learned[arm])) for arm in SOG_ARMS):
                if args.diagnostics_only:
                    emit(stream, kind='diagnostics', game=game.name, seed=seed, assembly=label,
                         fits=fit[label], policy_reduction=args.reduction,
                         archive_prefix_replay_abs_error=replay.get(label),
                         parameters=sum(p.numel() for p in learned[label].parameters()),
                         **diagnostics(game, target, t, learned[label], label, explicit=True))
                    continue
                blueprint(game, src, t, explicit=True)
                samples = []
                for _ in range(8):
                    start = perf_counter()
                    _, calls = blueprint(game, src, t, explicit=True)
                    samples.append(perf_counter()-start)
                emit(stream, kind='inference', game=game.name, seed=seed, assembly=label,
                     fits=fit[label], policy_reduction=args.reduction,
                         archive_prefix_replay_abs_error=replay.get(label), nnue_forwards=calls, median_seconds=float(np.median(samples)))
        return
    start = perf_counter()
    adapter = ArrayAdapter(game)
    problem = DepthProblem(adapter, horizon=2)
    build = perf_counter()-start
    emit(stream, kind='cut_parity', game=game.name, abs_q_error_per_seat=exact_cut_parity(game, problem, sigma, t))
    for seed in args.seeds:
        learned, fit, replay = models(args, game, sigma, seed)
        joint = learned['BPV']
        configs = [(arm, dict.fromkeys('BPV', learned[arm])) for arm in SOG_ARMS] if args.sog else [
            ('joint', dict.fromkeys('BPV', joint)), ('independent', learned)]
        for arm, source in configs:
            start = perf_counter()
            p, calls = blueprint(game, source, t, explicit=args.sog)
            elapsed = perf_counter()-start
            p0 = game.exploit(p)
            h = {c: fit[arm] if args.sog else (fit['BPV'] if arm == 'joint' else fit[c]) for c in 'PV'}
            h['B'] = None if args.sog else (fit['BPV'] if arm == 'joint' else fit['B'])
            for boundary in ('exact', 'learned'):
                start = perf_counter()
                leaf = FrozenBoundary(problem, p, source['V'] if boundary == 'learned' else None, t)
                search = RecursiveCFR(problem, leaf, p)
                setup_seconds = perf_counter()-start
                optimization = 0.
                for rounds in range(max(args.rounds)+1):
                    if rounds:
                        start = perf_counter()
                        search.step()
                        optimization += perf_counter()-start
                    if rounds in args.rounds:
                        candidate = p if rounds == 0 else search.strategy()
                        start = perf_counter()
                        score = game.exploit(candidate)
                        evaluation = perf_counter()-start
                        emit(stream, kind='search', game=game.name, seed=seed, assembly=arm, fits=h,
                             boundary=boundary, policy_reduction=args.reduction,
                             archive_prefix_replay_abs_error=replay.get(arm), horizon=2, rounds=rounds, direct_exploit_native=p0,
                             exploit_native=score, active_rows=int(problem.active.sum()),
                             history_visits=search.work.prefix, setup_history_visits=problem.setup_visits+leaf.setup_visits,
                             nnue_calls=leaf.forward_calls, nnue_public_rows=len(leaf.ids)*leaf.forward_calls,
                             neural_unsupported=search.work.neural_unsupported, inference_seconds=leaf.inference_seconds,
                             range_seconds=leaf.range_seconds, tree_build_seconds=build, setup_seconds=setup_seconds,
                             blueprint_forward_calls=calls, blueprint_inference_seconds=elapsed,
                             evaluation_seconds=evaluation, search_seconds=optimization,
                             optimizer_seconds=optimization-leaf.inference_seconds-leaf.range_seconds)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', choices=LADDER,
                        default=('kuhn', 'kuhn13', 'leduc', 'ld6'))
    parser.add_argument('--seeds', nargs='+', type=int, default=(0, 42))
    parser.add_argument('--rounds', nargs='+', type=int, default=(0, 16, 64))
    parser.add_argument('--fits', type=int, default=8)
    parser.add_argument('--sog', action='store_true')
    parser.add_argument('--reduction', choices=('mean', 'public_sum'), default='mean')
    parser.add_argument('--diagnostics-only', action='store_true', help='measure saved endpoints without search')
    parser.add_argument('--timing-only', action='store_true', help='benchmark explicit-belief SoG deployment')
    args = parser.parse_args()
    if (args.timing_only or args.diagnostics_only) and not args.sog:
        parser.error('timing-only requires --sog')
    if not (args.timing_only or args.diagnostics_only) and any(name in LADDER[:3] for name in args.games):
        parser.error('matrix games have no continuation boundary')
    torch.set_num_threads(1)
    with args.output.open('w', buffering=1) as stream:
        for name in args.games:
            run(args, LD6Benchmark() if name == 'ld6' else Benchmark(name), stream)


if __name__ == '__main__':
    main()
