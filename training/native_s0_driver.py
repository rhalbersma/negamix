# SPDX-License-Identifier: BSL-1.0
"""Native S0 adapter for the calibration controller (`calibrate.py --s0-driver`): `python native_s0_driver.py PLAN RESULT`.

Contract (the controller's `search_stage`, read at research/calibration-controller deda698/69cadce):
  PLAN   {game, parent, target, s8_revision, workspace, seats, seeds, window, checkpoints{seed: {path, sha256}}}
  RESULT {request_id, engine_revision, backend, range_mode, optimizer, parity{policy_max_abs, value_max_abs,
          incremental_accumulator_max_abs}, move_budget_ns, trials{seed: [row, ...]}, ...}
with request_id = sha256 of the canonical JSON of PLAN (`calibration_state.identifier`, reproduced below byte for byte)
and each trial row carrying `fit` (consecutive), `exact_deployed`, `move_ns`, `public_expansions`,
`private_histories`, `regret_updates`, `nnue_evaluations`, `peak_bytes`, `persistent_bytes`, `interventions`.

What runs (see docs/native-s0-verification.md for the definitions and the open questions):
  1. Engine pin. The native engine is the depth-limited recursive PDCFR+ search of `claude/native-search-s7` at
     ENGINE_REF (= the controller's S8_REF). The adapter lives in newer commits but never changes the engine: every
     ENGINE_PATHS file must be identical to ENGINE_REF in this checkout, and the extension must be newer than every
     tracked engine source. Otherwise the driver refuses (no RESULT).
  2. Export (`s0_export.py`, isolated interpreter, controller code only): weights, chart fingerprint, reference outputs.
  3. Chart identity: the engine's chart for the mapped game (lp3 -> leduc) must equal the checkpoint's chart exactly,
     and both exploitability implementations must agree on two test profiles (units).
  4. Inference: a float64 NumPy implementation of NegamixNNUE whose feature-transformer accumulators are built
     incrementally along public parent edges (child = parent + added - removed feature rows). Parity against the
     controller's PyTorch full recompute at every public state and every range probe: accumulators, policy, values
     (rule units). The search uses this implementation.
  5. Trials per seed: the S6 neural-check search (fixed S4 rule, exact acceptance tau = 1e-2, network candidates
     checked exactly, cold correction otherwise), one row per `rounds_per_row` outer PDCFR+ rounds; `exact_deployed`
     is the exact exploitability of the deployed (stitched) full-game profile after that row, in chart units.
Unsupported games (lp13, mia: no native rules in the engine) and any failed precondition exit nonzero without writing
RESULT, so no stale report is cached under the plan's identifier.
"""

import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ENGINE_REF = '78c19ed08e9e5faee0ca6f3327a6c627feba3941'
ENGINE_PATHS = ('cpp', 'training/native_search.py', 'training/neural_boundary.py', 'training/negamix_nnue.py',
                'training/nnue_loop.py', 'training/closed_loop_cfr.py', 'training/generic_leduc_games.py')
NATIVE = {'kuhn': 'kuhn', 'kuhn13': 'kuhn13', 'lp3': 'leduc', 'ld6': 'ld6'}
PLAN_KEYS = {'game', 'parent', 'target', 's8_revision', 'workspace', 'seats', 'seeds', 'window', 'checkpoints'}
# Search configuration per native game (declared before any run; overridable with NEGAMIX_S0_CONFIG=<json file>).
DEFAULTS = {
    'kuhn': dict(horizon='d1', iterations=256, check=16, rounds_per_row=8, warmup_rows=None, move_budget_ns=2e9),
    'kuhn13': dict(horizon='d1', iterations=256, check=16, rounds_per_row=8, warmup_rows=None, move_budget_ns=2e10),
    'leduc': dict(horizon='round', iterations=256, check=16, rounds_per_row=32, warmup_rows=None, move_budget_ns=6e10),
    'ld6': dict(horizon='d2', iterations=32, check=4, rounds_per_row=1, warmup_rows=None, move_budget_ns=6e11),
}
TAU = 1e-2
PARITY_LIMIT = 1e-8
BUDGET_UNIT = 'one search invocation at a public decision (move_ns per invocation; cumulative work in the rows)'
INFERENCE = dict(path='numpy-float64-incremental', native_cpp=False,
                 verified_against="the controller's PyTorch full recompute (parity block)",
                 valid_for='correctness certification; native performance comparisons require native C++ inference')


class Refusal(RuntimeError):
    pass


class Export(dict):
    """A loaded export (NpzFile interface: `files` and item access)."""

    @property
    def files(self):
        return list(self)


# --------------------------------------------------------------------------------------------- controller semantics
def canonical(value):
    """calibration_state.canonical (identical)."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def identifier(value):
    """calibration_state.identifier (identical): sha256 of the canonical JSON."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    """calibration_state.write (identical layout): sorted, indented, no NaN, atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_plan(path):
    plan = json.loads(Path(path).read_text(encoding='utf-8'))
    if set(plan) != PLAN_KEYS:
        raise Refusal(f'plan keys {sorted(plan)} differ from the contract {sorted(PLAN_KEYS)}')
    if plan['seats'] != 2 or not isinstance(plan['window'], int) or plan['window'] < 1:
        raise Refusal('plan needs seats = 2 and a positive integer window')
    if not isinstance(plan['target'], (int, float)) or not plan['target'] > 0:
        raise Refusal('plan needs a positive target')
    if sorted(str(s) for s in plan['seeds']) != sorted(plan['checkpoints']):
        raise Refusal('one checkpoint per plan seed is required')
    return plan


def checkpoint_path(plan, seed):
    """controller `verified`: the artifact must lie inside the workspace and match its sha256."""
    base = Path(plan['workspace']).resolve()
    evidence = plan['checkpoints'][str(seed)]
    path = (base/evidence['path']).resolve()
    if not path.is_relative_to(base) or not path.is_file() or digest(path) != evidence['sha256']:
        raise Refusal(f"missing or incompatible checkpoint {evidence['path']}")
    return path


def controller_training(plan):
    """The controller's training/ directory: NEGAMIX_CONTROLLER_ROOT, else the checkout enclosing the workspace."""
    needed = ('nnue_loop.py', 'closed_loop_cfr.py', 'negamix_nnue.py')
    env = os.environ.get('NEGAMIX_CONTROLLER_ROOT')
    if env:
        training = Path(env)/'training'
        if all((training/name).is_file() for name in needed):
            return training
        raise Refusal(f'NEGAMIX_CONTROLLER_ROOT={env} has no training code to read the checkpoint')
    for root in Path(plan['workspace']).resolve().parents:
        if (root/'training'/'calibrate.py').is_file() and all((root/'training'/n).is_file() for n in needed):
            return root/'training'
    raise Refusal('controller checkout not found (set NEGAMIX_CONTROLLER_ROOT)')


# --------------------------------------------------------------------------------------------- engine pin
def engine_pin(root=ROOT):
    """The engine files are those of ENGINE_REF and the extension was built after them; returns evidence."""
    git = ['git', '-C', str(root)]
    try:
        head = subprocess.run(git + ['rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        subprocess.run(git + ['merge-base', '--is-ancestor', ENGINE_REF, 'HEAD'], check=True, capture_output=True)
        diff = subprocess.run(git + ['diff', '--name-only', ENGINE_REF, '--', *ENGINE_PATHS], capture_output=True,
                              text=True, check=True).stdout.split()
        untracked = subprocess.run(git + ['ls-files', '--others', '--exclude-standard', '--', *ENGINE_PATHS],
                                   capture_output=True, text=True, check=True).stdout.split()
        tree = subprocess.run(git + ['rev-parse', f'{ENGINE_REF}:cpp'], capture_output=True, text=True,
                              check=True).stdout.strip()
        sources = subprocess.run(git + ['ls-files', '--', 'cpp'], capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError) as error:
        raise Refusal(f'engine pin cannot be verified: {error}') from error
    if diff or untracked:
        raise Refusal(f'engine files differ from {ENGINE_REF}: {sorted(diff + untracked)}')
    sys.path.insert(0, str(root/'training'))
    from native_search import load
    ns = load()
    built = Path(ns.__file__).stat().st_mtime
    newest = max((root/p).stat().st_mtime for p in sources if (root/p).is_file())
    if built < newest:
        raise Refusal('the native extension is older than the engine sources: rebuild cpp/')
    return ns, dict(head=head, engine_ref=ENGINE_REF, cpp_tree=tree, extension=str(ns.__file__),
                    extension_sha256=digest(ns.__file__))


# --------------------------------------------------------------------------------------------- inference
def crelu(x):
    return np.clip(x, 0., 1.)


def masked_softmax(logits, mask):
    active = mask.any(-1, keepdims=True)
    z = np.where(mask, logits, -np.inf)
    z = np.where(active, z, 0.)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    p = e/e.sum(-1, keepdims=True)
    return np.where(mask, p, 0.)


def normalize(x):
    s = x.sum(-1, keepdims=True)
    return x/np.where(s > 0, s, 1.)


class IncrementalNNUE:
    """NegamixNNUE forward (float64 NumPy) with incrementally maintained feature-transformer accumulators."""

    def __init__(self, export):
        self.meta = json.loads(str(export['meta']))
        self.w = {k: export[f'w:{k}'] for k in export['weight_names']}
        self.T, self.A = self.meta['types'], self.meta['actions']
        self.joint_input, self.independent = self.meta['joint_input'], self.meta['independent_chance']
        idx, off = export['feature_indices'], export['feature_offsets']
        self.bags = [idx[off[j]:off[j + 1]] for j in range(len(off) - 1)]             # 2 bags per public state
        self.parent = export['parent'][:, 0]
        self.depth = export['depth']
        self.updates = 0                                                                 # feature rows added/removed
        self.acc = self.incremental()

    def full(self, o):
        W, b = self.w['transform.weight'], self.w['transform_bias']
        return np.stack([W[self.bags[2*o + s]].sum(0) + b for s in (0, 1)])

    def incremental(self):
        W = self.w['transform.weight']
        n = len(self.parent)
        acc = np.zeros((n, 2, W.shape[1]))
        for o in sorted(range(n), key=lambda o: self.depth[o]):
            p = int(self.parent[o])
            if p < 0:
                acc[o] = self.full(o)
                continue
            for s in (0, 1):
                child, prev = np.sort(self.bags[2*o + s]), np.sort(self.bags[2*p + s])
                added, removed = multiset_difference(child, prev), multiset_difference(prev, child)
                acc[o, s] = acc[p, s] + W[added].sum(0) - W[removed].sum(0)
                self.updates += len(added) + len(removed)
        return acc

    def forward(self, obs, ranges, compat, type_mask, legal):
        w = self.w
        x = crelu(self.acc[obs]).reshape(len(obs), -1)
        h = crelu(x @ w['shared.weight'].T + w['shared.bias'])
        r = normalize(ranges*type_mask)
        parts = [h, r.reshape(len(obs), -1)]
        if self.joint_input:
            if self.independent:
                c0, c1 = compat
                m0, m1 = c0*r[:, 0], c1*r[:, 1]
                t0, t1 = m0.sum(1, keepdims=True), m1.sum(1, keepdims=True)
                bad = ((t0 <= 0) | (t1 <= 0))
                b0 = np.where(bad, 0., m0/np.where(t0 > 0, t0, 1.))
                b1 = np.where(bad, 0., m1/np.where(t1 > 0, t1, 1.))
                joint = b0[:, :, None]*b1[:, None, :]
            else:
                mass = compat*r[:, 0, :, None]*r[:, 1, None, :]
                total = mass.sum((1, 2), keepdims=True)
                joint = mass/np.where(total > 0, total, 1.)
            parts.append(joint.reshape(len(obs), -1))
        z = crelu(np.concatenate(parts, 1) @ w['strategic.weight'].T + w['strategic.bias'])
        values = (z @ w['value.weight'].T + w['value.bias']).reshape(-1, 2, self.T)
        logits = (z @ w['policy.weight'].T + w['policy.bias']).reshape(-1, 2, self.T, self.A)
        policy = masked_softmax(logits, np.broadcast_to(legal[:, None, None, :], logits.shape))
        return values, policy


def multiset_difference(a, b):
    """Elements of sorted a not matched in sorted b (with multiplicity)."""
    out, j = [], 0
    for x in a:
        while j < len(b) and b[j] < x:
            j += 1
        if j < len(b) and b[j] == x:
            j += 1
        else:
            out.append(x)
    return np.asarray(out, dtype=np.int64)


def parity(model, export):
    """Maximum absolute differences against the controller's full-recompute PyTorch reference."""
    mask, legal = export['type_mask'], export['legal']
    n = len(mask)
    obs = np.arange(n)
    compat = ((export['chance_factors_0'], export['chance_factors_1']) if 'chance_factors_0' in export.files
              else export['chance'])
    acc = float(np.abs(model.acc.reshape(n, -1) - export['ref_accumulators'].reshape(n, -1)).max())
    pol = val = 0.
    scale = model.meta['scale']
    for k, r in enumerate(export['probes']):
        v, p = model.forward(obs, r, compat, mask, legal)
        val = max(val, float((scale*np.abs(v - export['ref_values'][k])*mask).max()))
        pol = max(pol, float(np.abs(p - export['ref_policy'][k]).max()))
    return dict(policy_max_abs=pol, value_max_abs=val, incremental_accumulator_max_abs=acc,
                probes=int(len(export['probes'])), public_states=int(n), accumulator_feature_updates=int(model.updates))


# --------------------------------------------------------------------------------------------- engine network
def engine_network(export, native):
    """FrozenNetwork (the engine's S6 evaluator) on this repository's chart for `native`, with the checkpoint's
    weights and IncrementalNNUE as its forward; refuses unless the chart equals the checkpoint's."""
    import torch
    from closed_loop_cfr import Experiment
    from neural_boundary import FrozenNetwork
    from nnue_loop import NNUELoop, Setup
    from dataclasses import fields

    meta = json.loads(str(export['meta']))
    cfg = {f.name: meta['cfg'][f.name] for f in fields(Experiment) if f.name in meta['cfg']}
    cfg['game'] = native
    setup = {f.name: meta['setup'][f.name] for f in fields(Setup) if f.name in meta['setup']}
    game = NNUELoop(Experiment(**cfg), Setup(**setup)).game
    checks = dict(row_obs=game.row_obs, row_rank=game.row_rank, seat=game.seat, parent=game.parent, depth=game.depth,
                  legal=game.legal, chance=game.chance, counts=np.asarray(game.game.counts),
                  feature_indices=game.features.indices.numpy(), feature_offsets=game.features.offsets.numpy())
    for key, value in checks.items():
        ref = export[key]
        if np.shape(value) != ref.shape or not np.array_equal(np.asarray(value), ref):
            raise Refusal(f'chart field {key} differs between the engine and the checkpoint')
    if float(game.scale) != meta['scale'] or len(game.features.vocabulary) != int(export['vocabulary']):
        raise Refusal('chart scale or feature vocabulary differs')
    model = IncrementalNNUE(export)

    class Network(FrozenNetwork):
        def __init__(self):            # FrozenNetwork's attributes, without its checkpoint loader
            torch.set_num_threads(1)
            self.path, self.playing_path, self.cfg, self.setup_dict = 'export', None, cfg, setup
            self.game = game
            self.net = None
            self.name, self.rounds = native, meta['rounds']
            self.scale, self.T, self.A = float(game.scale), game.channels, game.width
            self.type_mask = export['type_mask']
            self.factors = getattr(game, 'chance_factors', None) if getattr(game, 'independent_chance', False) else None
            self.prefix = getattr(game, 'type_prefix', None)
            self.dense_rows = {(int(o), int(r)): i for i, (o, r) in enumerate(zip(game.row_obs, game.row_rank))}
            self.counts = game.game.counts
            self.subtrees = {}
            self.forwards = self.states_evaluated = self.max_states = 0
            self.seconds = 0.

        def parameters(self):
            return sum(v.size for v in model.w.values())

        def parameter_bytes(self):
            return sum(v.nbytes for v in model.w.values())

        def workspace_bytes(self, states):
            m = model.meta
            per = 4*m['accumulator'] + 2*m['width'] + model.w['strategic.weight'].shape[1] + 6*self.T + 4*self.T*self.A
            return int(states*per*8)

        def forward(self, obs, ranges):
            t0 = time.perf_counter()
            obs = np.asarray(obs)
            compat = tuple(c[obs] for c in self.factors) if self.factors is not None else game.chance[obs]
            v, p = model.forward(obs, np.asarray(ranges), compat, self.type_mask[obs], game.legal[obs])
            self.forwards += 1
            self.states_evaluated += len(obs)
            self.max_states = max(self.max_states, len(obs))
            self.seconds += time.perf_counter() - t0
            return dict(values=torch.from_numpy(v), policy=torch.from_numpy(p))

    return Network(), model


# --------------------------------------------------------------------------------------------- trials
COUNTERS = ('histories', 'nested_histories', 'provisional_histories', 'continuation_histories', 'rows_updated',
            'nested_rows_updated', 'boundary_requests', 'neural_candidates', 'neural_accepted')


def trial(ns, native, net, conf, rows):
    from neural_boundary import Provider
    adaptive = dict(rule=0, low=conf['check'], check=conf['check'], tolerance=TAU, commitments=True, neural=True,
                    forget=True)
    search = ns.Search(native, 'materialized', conf['horizon'], 'nested', nested_iterations=conf['iterations'],
                       adaptive=adaptive)
    search.set_neural(Provider(net, search))
    before = {k: 0 for k in COUNTERS}
    evaluated = 0
    total_ns = 0
    cumulative = dict(public_expansions=0, private_histories=0, regret_updates=0, nnue_evaluations=0, interventions=0)
    decisions = public_decisions(ns, native)
    out = []
    for fit in range(1, rows + 1):
        # one search invocation at the root public decision: its rounds and the deployment of the full profile
        t0 = time.perf_counter_ns()
        search.advance(conf['rounds_per_row'])
        profile = search.stitch_accumulated()
        move_ns = time.perf_counter_ns() - t0
        total_ns += move_ns
        w = search.work()
        d = {k: w[k] - before[k] for k in COUNTERS}
        before = {k: w[k] for k in COUNTERS}
        mem = search.memory()
        persistent = mem['strategic'] + mem['continuation_average'] + mem['blueprint'] + mem['replay_log']
        row = dict(
            fit=fit, rounds=fit*conf['rounds_per_row'], exact_deployed=float(ns.exploit(native, profile)),
            move_ns=int(move_ns),
            public_expansions=int(d['boundary_requests']),
            private_histories=int(d['histories'] + d['nested_histories'] + d['provisional_histories']
                                  + d['continuation_histories']),
            regret_updates=int(d['rows_updated'] + d['nested_rows_updated']),
            nnue_evaluations=int(net.states_evaluated - evaluated),
            peak_bytes=int(sum(mem.values()) + net.parameter_bytes() + net.workspace_bytes(max(net.max_states, 1))),
            persistent_bytes=int(persistent),
            interventions=int(d['neural_candidates'] - d['neural_accepted']),
            decisions_searched=1, public_decisions_served=decisions, cumulative_ns=int(total_ns),
            load=list(os.getloadavg()))
        for k in cumulative:
            cumulative[k] += row[k]
            row[f'cumulative_{k}'] = int(cumulative[k])
        out.append(row)
        evaluated = net.states_evaluated
    return out


def public_decisions(ns, native):
    """Public decision states of the game (each gets its deployed policy from the root invocation)."""
    info = ns.game_info(native)
    return int(len({int(g[0]) for g in np.asarray(info['groups'])}))


def configuration(native):
    conf = dict(DEFAULTS[native])
    path = os.environ.get('NEGAMIX_S0_CONFIG')
    if path:
        conf.update(json.loads(Path(path).read_text()).get(native, {}))
    return conf


def run(plan_path, result_path):
    plan = read_plan(plan_path)
    if plan['s8_revision'] != ENGINE_REF:
        raise Refusal(f"plan pins engine {plan['s8_revision']}, this adapter runs {ENGINE_REF}")
    native = NATIVE.get(plan['game'])
    if native is None:
        raise Refusal(f"game {plan['game']} has no native rules in engine {ENGINE_REF[:7]}")
    ns, pin = engine_pin()
    controller = controller_training(plan)
    conf = configuration(native)
    rows = plan['window'] + (conf['warmup_rows'] if conf['warmup_rows'] is not None else plan['window'])
    trials, parities, exports = {}, [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for seed in plan['seeds']:
            path = checkpoint_path(plan, seed)
            out = Path(tmp)/f'{seed}.npz'
            subprocess.run([sys.executable, '-I', str(Path(__file__).with_name('s0_export.py')), str(controller),
                            str(path), str(out)], check=True)
            with np.load(out, allow_pickle=False) as data:
                export = Export({k: data[k] for k in data.files})
            net, model = engine_network(export, native)
            p = parity(model, export)
            units = max(abs(float(ns.exploit(native, export['test_uniform'])) - float(export['exploit_uniform'])),
                        abs(float(ns.exploit(native, export['test_dirichlet'])) - float(export['exploit_dirichlet'])))
            p['exploit_units_max_abs'] = units
            if units > 1e-12:
                raise Refusal(f'exploitability units differ between the engine and the checkpoint chart ({units:.3g})')
            parities.append(p)
            exports[str(seed)] = dict(checkpoint=plan['checkpoints'][str(seed)],
                                      controller_revision=json.loads(str(export['meta']))['controller_revision'])
            trials[str(seed)] = trial(ns, native, net, conf, rows)
    worst = {k: max(p[k] for p in parities) for k in ('policy_max_abs', 'value_max_abs', 'incremental_accumulator_max_abs')}
    result = dict(
        request_id=identifier(plan), engine_revision=ENGINE_REF, backend='native-c++', range_mode='explicit',
        optimizer='pdcfr+', parity=dict(worst, limit=PARITY_LIMIT, per_seed=parities), move_budget_ns=float(conf['move_budget_ns']),
        budget=dict(move_budget_ns=float(conf['move_budget_ns']), status='provisional', applies_to=BUDGET_UNIT,
                    declared_by='driver configuration until #105 decides who declares it'),
        inference=INFERENCE,
        trials=trials, game=plan['game'], native_game=native, configuration=conf, tau=TAU, engine_pin=pin,
        checkpoints=exports, peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        semantics=dict(
            fit='consecutive deployment index: row k is the deployed profile after k*rounds_per_row outer rounds',
            exact_deployed='exact exploitability of the stitched deployed full-game profile, chart units',
            move_ns=('wall time of one search invocation at a public decision (the root): its outer rounds, with exact '
                     'checks and corrections, and the deployment of the full profile'),
            decisions='each row is one invocation at the root public decision; its deployed profile serves all '
                      'public_decisions_served decisions without re-search (per-decision re-search is S8)',
            cumulative='cumulative_* keys: work summed over the rows so far (cumulative_ns: wall time)',
            public_expansions='boundary public states evaluated (continuations expanded) in the row',
            private_histories='histories visited by the prefix, nested, provisional and continuation passes',
            regret_updates='information-set rows updated (prefix and nested PDCFR+)',
            nnue_evaluations='public states evaluated by the network',
            peak_bytes='engine-accounted bytes (Search.memory) + network parameters + largest inference workspace',
            persistent_bytes='strategic state kept between rows: prefix tables, continuation averages, blueprint, log',
            interventions='network candidates rejected by the exact check (each replaced by an exact correction)'))
    if not all(math.isfinite(v) for v in worst.values()):
        raise Refusal('non-finite parity')
    write(result_path, result)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print('usage: native_s0_driver.py PLAN RESULT', file=sys.stderr)
        return 2
    try:
        run(*argv)
    except Refusal as error:
        print(f'native S0 adapter refused: {error}', file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
