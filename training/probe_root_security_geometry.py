"""Root loss decomposition, landscape and trajectory audit. BSL-1.0."""

import argparse
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_neural_tree import policy
from pinned_root_oracle import PinnedOracle
from root_equilibrium_replay import decomposition, orbit
from root_security_geometry import RootGeometry, components
from run_generic_negamix import assumptions
from run_negamix_implicit import write
from run_negamix_nested import lines


METHODS = ('cfr+', 'dcfr', 'mmd')
BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def slice_basis(game, oracle, nash):
    base = nash.copy()
    rows = oracle.rows
    n = game.counts[rows[0]]
    if len(rows)==1 and n==3:
        i = rows[0]
        base[i] = [1., 0., 0.]
        axes = np.zeros((2, *base.shape))
        axes[:, i] = [[-1., 1., 0.], [-1., 0., 1.]]
    else:
        chosen = rows[[0, -1]] if len(rows)>1 else rows
        axes = np.zeros((len(chosen), *base.shape))
        for j, i in enumerate(chosen):
            base[i, :game.counts[i]] = [1., 0.]
            axes[j,i,:2] = [-1., 1.]
    return base, axes


def measure(name, file, archive):
    game = load_game(name)
    oracle = PinnedOracle(game)
    geometry = RootGeometry(oracle)
    eq = next(p for _, p in assumptions(game, name))
    origin, axes = slice_basis(game, oracle, eq)
    n = len(axes)
    tangent = axes.reshape(n, -1).T
    # Compile before measuring the timed update loops.
    neutral = policy(np.ones((len(game.counts), game.data[-1])), game.counts)
    for mode in METHODS:
        list(orbit(game, neutral, mode, (1,)))
    start = policy(np.random.default_rng(42).uniform(.2, 1., neutral.shape), game.counts)
    with gzip.open(file, 'wt') as out:
        grid = np.linspace(0., 1., 25)
        for ab in np.ndindex(*(len(grid),)*n):
            uv = grid[list(ab)]
            if name in ('rps', 'perturbed') and uv.sum() > 1+1e-12:
                continue
            p = origin + np.einsum('i,ijk->jk', uv, axes)
            p[p<0.] = 0.
            v = geometry.at(p)
            write(out, dict(section='slice', game=name, xy=uv.tolist(),
                            loss=(oracle.equilibrium.value-v.value)*1e6,
                            slope=(tangent.T@v.gradient.ravel()).tolist(),
                            active=int(np.sum(v.security.ineqlin.marginals < -1e-10))))
        for mode in METHODS:
            last = None
            for sample in orbit(game, start, mode, BUDGETS):
                for kind in ('current', 'average'):
                    p = getattr(sample, kind)
                    clock = perf_counter()
                    parts = decomposition(oracle, p)
                    plane = geometry.at(p)
                    lp_seconds = perf_counter()-clock
                    offset = np.zeros_like(p)
                    offset[oracle.rows] = p[oracle.rows]-origin[oracle.rows]
                    uv = np.linalg.lstsq(tangent, offset.ravel(), rcond=None)[0]
                    miss = float(np.linalg.norm(offset.ravel()-tangent@uv))
                    alignment = predicted = actual = None
                    if last is not None and kind=='current':
                        old, old_v, old_plane = last
                        d = p-old
                        predicted = float(np.sum(d*old_plane))
                        actual = plane.value-old_v
                        denom = np.linalg.norm(d[oracle.rows])*np.linalg.norm(old_plane[oracle.rows])
                        alignment = predicted/denom if denom else None
                        if actual > predicted+2e-8:
                            raise ValueError('dual plane violated')
                    if kind=='current':
                        grad = plane.gradient.copy()
                        for i in oracle.rows:
                            grad[i,:game.counts[i]] -= grad[i,:game.counts[i]].mean()
                        last = (p, plane.value, grad)
                    write(out, dict(section='trajectory', game=name, method=mode, kind=kind,
                                    updates=sample.step, critic_sweeps=2*sample.step,
                                    seconds=sample.elapsed, oracle_seconds=lp_seconds, **parts,
                                    xy=uv.tolist(), projection_error=miss,
                                    alignment=alignment, predicted=predicted, observed=actual,
                                    root=p[oracle.rows].tolist()))
        for record in lines(archive/f'{name}.jsonl.gz'):
            if record['mode']=='direct':
                upper, lower = record['br'][0], -record['br'][1]
            else:
                upper, lower = record['equilibrium_upper'], record['witness_lower']
            p = neutral.copy()
            p[oracle.rows] = record['root']
            pinned = oracle.solve(p).value
            parts = components(upper, oracle.equilibrium.value, pinned, lower)
            assert abs(sum(parts[k] for k in ('game_value','root_loss','continuation'))
                       -parts['bound']) < 1e-13
            assert min(parts.values()) >= -2e-9
            assert abs(pinned-record['security']) < 2e-8
            write(out, dict(section='pr41', game=name, method=record['mode'],
                            stage=record['stage'], kind=record['kind'],
                            optimizer=record['optimizer'], budget=record['total_effort'],
                            seconds=record['seconds'], exploit_micro=record['exploit_micro'],
                            **{k:1e6*v for k,v in parts.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive', type=Path,
                        default=Path('results/negamix-root-adaptive/raw'))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for name in GAMES_ORDER:
        measure(name, args.output/f'{name}.jsonl.gz', args.archive)
        print(name, flush=True)


if __name__ == '__main__':
    main()
