# SPDX-License-Identifier: BSL-1.0
"""Matched frozen-teacher NNUE objective subsets, using the Phase A recipe."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from generic_neural_tree import policy
from ld6_benchmark import LD6Benchmark
from negamix_nnue import NegamixNNUE, distribution_kl
from nnue_loop import PlayingFitter, Setup, deployed_policy, snapshot_targets

LADDER = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13', 'leduc', 'ld6')
LETTERS = dict(B='belief', V='value', P='policy')
ARMS = ('B', 'P', 'V', 'BP', 'BV', 'PV', 'BPV')
SOG_ARMS = ('BPV', 'PV', 'PV20', 'PV100')


def objective_weights(arm):
    policy_weight = {'PV20': .05, 'PV100': .01}.get(arm, float('P' in arm))
    return dict(belief=float('B' in arm), policy=policy_weight, value=float('V' in arm))


ARCHIVES = {'P': 'A-policy', 'BPV': 'A-equal'}


def save_tensor_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def read_checkpoint(path):
    with gzip.open(path, 'rb') as f:
        return torch.load(f, weights_only=False)  # pinned, repository-owned Phase A archive


def teacher(root, game):
    name = game.name
    if name == 'ld6':
        path = root/'results/ld6-four-quadrant/q1-pdcfr+/1e-6.npz'
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['groups'], game.game.groups)
            average = data['average']
    else:
        path = root/f'results/four-quadrant-convergence/q1/{name}/first-micro.pt.gz'
        average = read_checkpoint(path)['state'][2]
    return policy(average, game.game.counts), path.relative_to(root)


def model_for(game, seed):
    product = getattr(game, 'independent_chance', False)
    return NegamixNNUE(len(game.features.vocabulary), game.channels, game.width,
                       joint_input=not product, independent_chance=product).double().initialize(30000+seed)


class SubsetFitter(PlayingFitter):
    """The parent owns both persistent Adam instances and every LR update."""

    def __init__(self, game, model, setup, arm, reduction="mean"):
        super().__init__(game, model, setup)
        self.weights = objective_weights(arm)
        self.reduction = reduction

    def losses(self, tensors):
        _, losses, out = super().losses(tensors)
        if self.reduction == 'public_sum':
            # Identical numerator. Change denominator from action rows to public states.
            multiplier = tensors['policy_weight'].sum()/len(tensors['policy_weight'])
            losses['policy'] = losses['policy']*multiplier
        total = sum(self.weights[name]*v for name, v in losses.items() if self.weights[name])
        return total, losses, out


    def interference(self, tensors):
        data = super().interference(tensors)
        for group in ('trunk', 'strategic'):
            report = data[group]
            report['weighted_grad_norm'] = {name: n*self.weights.get(name, 0.)
                                            for name, n in report['grad_norm'].items()}
        return data


def evaluate_net(game, model, target, ranges):
    t = target
    return model(game.features, t['compatibility'], t['type_mask'], t['legal'], ranges, need_joint=True)


def policy_errors(sigma, predicted, game):
    p, q = torch.from_numpy(sigma), torch.from_numpy(predicted)
    tv = .5*(p-q).abs().sum(dim=-1)
    return dict(tv_mean=tv.mean().item(), tv_max=tv.max().item(),
                kl_mean=distribution_kl(p, q).mean().item(), exploit_native=game.exploit(predicted))


def feature_rank(features):
    centered = features-features.mean(dim=0)
    singular = torch.linalg.svdvals(centered)
    mass = singular.sum()
    if mass == 0:
        return dict(rank=0, effective_rank=0.)
    normalized = singular/mass
    return dict(rank=int((singular > singular[0]*1e-10).sum()),
                effective_rank=torch.exp(-torch.xlogy(normalized, normalized).sum()).item())


@torch.no_grad()
def diagnostics(game, target, tensors, model, arm, sources=None, explicit=False):
    """Evaluate only trained heads. Exact teachers substitute where marked."""
    src = {letter: model for letter in LETTERS if letter in arm} if sources is None else sources
    t, results = tensors, {}
    exact = evaluate_net(game, model, t, t['ranges'])
    results['feature_rank'] = {'public': feature_rank(exact['latent']),
                               'strategic': feature_rank(exact['strategic_latent'])}
    learned = evaluate_net(game, src['B'], t, None) if 'B' in src else None
    if learned is not None:
        exact_b = torch.from_numpy(target.joint[target.possible]).flatten(1)
        fitted = learned['joint'][target.possible].flatten(1)
        tv = .5*(exact_b-fitted).abs().sum(1)
        results['belief'] = dict(tv_mean=tv.mean().item(), tv_max=tv.max().item(),
                                 kl_mean=distribution_kl(exact_b, fitted).mean().item())
    if 'V' in src:
        v = (exact if src['V'] is model else evaluate_net(game, src['V'], t, t['ranges']))['values']
        error = (v-t['values'])[target.value_mask]
        marginal = torch.from_numpy(np.stack((target.joint.sum(2), target.joint.sum(1)), axis=1))
        actor = torch.from_numpy(game.seat)
        scalar = (v*marginal).sum(-1)[torch.arange(len(actor)), actor]*(1-2*actor)
        sc_error = (scalar-torch.from_numpy(target.scalar))[target.possible]
        results['value'] = dict(typed_rmse=error.square().mean().sqrt().item(),
                                typed_mae=error.abs().mean().item(), typed_max=error.abs().max().item(),
                                scalar_max=sc_error.abs().max().item(), scalar_rmse=sc_error.square().mean().sqrt().item(),
                                scalar_mae=sc_error.abs().mean().item())
    results['contexts'] = {}
    if 'P' in src:
        for name in ('snapshot', 'own'):
            start = perf_counter()
            estimate, _ = deployed_policy(game, src['P'], name, t['ranges'])
            seconds = perf_counter()-start
            results['contexts'][name] = dict(**policy_errors(target.sigma, estimate, game),
                                              inference_seconds=seconds, policy_source='network')
        start = perf_counter()
        if explicit:
            return results
        if 'B' not in src:
            # Feeding an exact posterior is the teacher-conditioned control.
            results['contexts']['learned'] = dict(**results['contexts']['snapshot'], belief_source='teacher')
        else:
            if src['B'] is src['P']:
                rows = (game.row_obs, game.seat[game.row_obs], game.row_rank)
                estimate = learned['policy'].numpy()[rows]
            else:
                estimate, _ = deployed_policy(game, src['P'], 'snapshot', learned['learned_ranges'])
            results['contexts']['learned'] = dict(**policy_errors(target.sigma, estimate, game),
                                                  additional_policy_inference_seconds=perf_counter()-start,
                                                  belief_source='network')
    else:
        # Keep the strategic control explicit. A value or belief fit cannot
        # change direct exploitability while the policy is replaced by the teacher.
        results['contexts']['teacher_policy_control'] = dict(exploit_native=game.exploit(target.sigma))
    return results


def archive(root, game, sigma, arm, seed, fits):
    path = root/f'results/negamix-nnue/q3/{ARCHIVES[arm]}/{game.name}-{seed}'
    saved = read_checkpoint(path/'checkpoint.pt.gz')
    cfg, setup = saved['cfg'], saved['setup']
    expected_recipe = {'P': 'policy', 'BPV': 'equal'}[arm]
    if (cfg['seed'], cfg['game'], cfg['steps'], cfg['adam'], setup['phase'], setup['recipe']) != (
            seed, game.name, 128, 'persistent', 'A', expected_recipe) or setup.get('tremble', 0.) != 0.:
        raise ValueError(f'archive recipe mismatch: {path}')
    np.testing.assert_array_equal(policy(saved['state'][2], game.game.counts), sigma)
    model = model_for(game, seed)
    model.load_state_dict(saved['playing'])
    with gzip.open(path/'trace.jsonl.gz', 'rt') as stream:
        trace = [json.loads(line) for line in stream]
    selected = [r for r in trace if r['adam_steps'] <= 128*fits]
    if selected[-1]['adam_steps'] != 128*fits:
        raise ValueError(f'archive horizon missing: {path}')
    return model, selected, saved['adam_playing']//128, path.relative_to(root)


def emit(stream, **row):
    print(json.dumps(row, allow_nan=False), file=stream, flush=True)


def resume_fitter(args, game, sigma, arm, seed, model, fitter):
    saved = torch.load(args.resume/f'{game.name}-{seed}-{arm}.pt', weights_only=True)
    if saved['teacher_sha256'] != save_tensor_hash(sigma) or saved['arm'] != arm or saved['seed'] != seed:
        raise ValueError('resume checkpoint target or objective differs')
    model.load_state_dict(saved['model'])
    fitter.full = torch.optim.Adam(model.parameters())
    fitter.sparse = torch.optim.Adam([model.transform.weight])
    fitter.full.load_state_dict(saved['full'])
    fitter.sparse.load_state_dict(saved['sparse'])
    fitter.adam_steps = saved['fit']*128
    with (args.resume/f'{game.name}.jsonl').open() as stream:
        prefix = [r for line in stream if (r := json.loads(line))['kind']=='fit' and
                  r['arm']==arm and r['seed']==seed and r['fit'] <= saved['fit']]
    if prefix[-1]['fit'] != saved['fit'] or saved['fit'] >= args.fits:
        raise ValueError('resume checkpoint horizon differs')
    fitter.seconds = prefix[-1]['train_seconds']
    return prefix


def train_game(args, game_name):
    game = LD6Benchmark() if game_name == 'ld6' else Benchmark(game_name)
    sigma, provenance = teacher(args.root, game)
    setup = Setup('A', belief_input='factors' if getattr(game, 'independent_chance', False) else 'joint')
    target = snapshot_targets(game, sigma, setup=setup)
    tensors = target.tensors(game)
    exp = game.exploit(sigma)
    with (args.output/f'{game_name}.jsonl').open('w', buffering=1) as stream:
        emit(stream, kind='teacher', game=game_name, source=str(provenance), policy_sha256=save_tensor_hash(sigma),
             exploit_native=exp, max_terminal_utility=game.scale, public_rows=len(game.seat),
             information_rows=len(game.row_obs), private_types=game.ntypes,
             max_strategic_choices_in_depth=int(game.depth.max())+1, full_batch_public_rows=len(game.seat),
             belief_degenerate=game.matrix, training_fits=args.fits, policy_reduction=args.reduction,
             policy_sum_to_mean_ratio=len(game.row_obs)/len(game.seat))
        for seed in args.seeds:
            models, horizon = {}, {}
            for arm in SOG_ARMS if args.sog else ARMS:
                if args.reuse is not None and arm in args.reuse_arms and not (
                        args.reduction == 'mean' and game_name in ('kuhn13', 'leduc') and arm in ARCHIVES):
                    reuse_model = args.reuse/f'{game_name}-{seed}-{arm}.pt'
                    if reuse_model.exists():
                        saved = torch.load(reuse_model, weights_only=True)
                        if (saved['fit'], saved['teacher_sha256']) != (args.fits, save_tensor_hash(sigma)):
                            raise ValueError(f'reuse teacher or horizon differs: {reuse_model}')
                        with (args.reuse/f'{game_name}.jsonl').open() as source:
                            for raw in source:
                                row = json.loads(raw)
                                if row['kind'] == 'fit' and row['seed'] == seed and row['arm'] == arm:
                                    row.get('contexts', {}).pop('learned', None)
                                    row.update(reused=True, weights=objective_weights(arm), policy_reduction=args.reduction)
                                    emit(stream, **row)
                        if args.save:
                            torch.save(saved, args.output/f'{game_name}-{seed}-{arm}.pt')
                        continue
                reused = args.reduction == 'mean' and game_name in ('kuhn13', 'leduc') and arm in ARCHIVES
                if reused:
                    model, prefix, horizon[arm], source = archive(args.root, game, sigma, arm, seed, args.fits)
                    for r in prefix:
                        fit = r['adam_steps']//128
                        if fit in {0, 1, *range(2, args.fits+1, 2), args.fits}:
                            # Archived policy-only belief/value readouts are intentionally excluded.
                            allowed = {k: v for k, v in r.items() if k.startswith(
                                ('deployed', 'policy_', 'value_', 'scalar_', 'belief_'))
                                and (arm != 'P' or k.startswith(('deployed_exact', 'policy_kl_mean_exact',
                                                                 'policy_tv_max_exact')))}
                            emit(stream, kind='archive_prefix', game=game_name, arm=arm, seed=seed, fit=fit,
                                 adam_steps=r['adam_steps'], fit_seconds=r['fit_seconds'],
                                 source=str(source), observations=allowed, gradients=r.get('interference'))
                    emit(stream, kind='archive_final', game=game_name, arm=arm, seed=seed, fit=horizon[arm],
                         parameters=sum(p.numel() for p in model.parameters()), source=str(source),
                         weights=objective_weights(arm), policy_reduction=args.reduction, **diagnostics(game, target, tensors, model, arm, explicit=args.sog))
                else:
                    model = model_for(game, seed)
                    fitter = SubsetFitter(game, model, setup, arm, args.reduction)
                    horizon[arm] = args.fits
                    begin = 0
                    if args.resume is not None:
                        prefix = resume_fitter(args, game, sigma, arm, seed, model, fitter)
                        for row in prefix:
                            emit(stream, **row)
                        begin = prefix[-1]['fit']+1
                    for fit in range(begin, args.fits+1):
                        if fit:
                            fitter.fit(tensors, fit*17, 128)
                        if fit in {0, 1, *range(2, args.fits+1, 2), args.fits}:
                            emit(stream, kind='fit', game=game_name, arm=arm, seed=seed, fit=fit,
                                 adam_steps=fitter.adam_steps, train_seconds=fitter.seconds,
                                 parameters=sum(p.numel() for p in model.parameters()),
                                 gradients=fitter.interference(tensors),
                                 weights=objective_weights(arm), policy_reduction=args.reduction, **diagnostics(game, target, tensors, model, arm, explicit=args.sog))
                    if args.save:
                        torch.save(dict(model=model.state_dict(), seed=seed, fit=args.fits, arm=arm,
                                        full=fitter.full.state_dict(), sparse=fitter.sparse.state_dict(),
                                        teacher_sha256=save_tensor_hash(sigma)),
                                   args.output/f'{game_name}-{seed}-{arm}.pt')
                models[arm] = model
            if args.sog:
                print(f'{game_name} seed {seed} completed', flush=True)
                continue
            joint = models['BPV']
            sources = {c: models[c] for c in LETTERS}
            for label, src in (('joint', {c: joint for c in LETTERS}), ('independent', sources)):
                start = perf_counter()
                row = diagnostics(game, target, tensors, src['P'], 'BPV', sources=src)
                emit(stream, kind='assembly', game=game_name, seed=seed, arm=label,
                     fits={c: horizon[c] if label == 'independent' else horizon['BPV'] for c in LETTERS},
                     parameters=sum(p.numel() for model in set(src.values()) for p in model.parameters()),
                     full_diagnostics_seconds=perf_counter()-start, **row)
            print(f'{game_name} seed {seed} completed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', choices=LADDER, default=LADDER)
    parser.add_argument('--seeds', nargs='+', type=int, default=(0, 42))
    parser.add_argument('--fits', type=int, default=8)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--sog', action='store_true', help='run BPV, PV, PV20 and PV100 with explicit deployment beliefs')
    parser.add_argument('--reductions', nargs='+', choices=('mean', 'public_sum'), default=('mean',))
    parser.add_argument('--reuse', type=Path, help='reuse final matched subset checkpoints and traces')
    parser.add_argument('--resume', type=Path, help='separate directory with all saved subset checkpoints')
    args = parser.parse_args()
    if args.fits < 1:
        parser.error('fits must be positive')
    if list(args.games) != sorted(set(args.games), key=LADDER.index):
        parser.error('games must be distinct and in ladder order')
    if args.resume is not None and args.resume.resolve() == args.output.resolve():
        parser.error('write resumed runs to a separate directory')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for game in args.games:
        for reduction in args.reductions:
            run = argparse.Namespace(**vars(args))
            run.reduction = reduction
            run.reuse_arms = ('BPV', 'PV')
            if args.sog:
                run.output = args.output/reduction
                run.output.mkdir(exist_ok=True)
            if reduction == 'public_sum':
                run.reuse = None
                if game in LADDER[:3] and 'mean' in args.reductions and args.save:
                    # Each matrix observation contains precisely one information row.
                    run.reuse = args.output/'mean'
                    run.reuse_arms = SOG_ARMS
            train_game(run, game)


if __name__ == '__main__':
    main()
