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
import re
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
NATIVE = {'kuhn': 'kuhn', 'kuhn13': 'kuhn13', 'lp3': 'leduc', 'ld6': 'ld6', 'lp13': 'lp13'}
EXTENSION_GAMES = {'lp13'}              # rules in cpp-ext, searched through negamix_search_ext (extension pin)
# Answers pending from #105 are isolated here, each with an explicit provisional default (NEGAMIX_S0_CONFIG may set
# them under "contract"); RESULT records the values used and that they are provisional.
CONTRACT = dict(
    on_refusal='exit',            # question 1: 'exit' (no RESULT, nonzero exit) | 'blocked' (RESULT, backend 'none')
    warmup_rows=None,             # question 2: rows before the window; None = one window
    inference_backend='numpy',    # owner decision: NumPy for certification; 'cpp' (native) for performance runs
    decision_mode='root',         # question 2: 'root' (one invocation serves every decision) | 'resolve' (one per
                                  #   frontier public decision, explicit ranges)
    budget_declared_by='driver configuration',   # question 3
    extension_pin='plan',         # question 7: the plan must pin an extension revision for extension games
)
PLAN_KEYS = {'game', 'parent', 'target', 's8_revision', 'workspace', 'seats', 'seeds', 'window', 'checkpoints'}
# Search configuration per native game (declared before any run; overridable with NEGAMIX_S0_CONFIG=<json file>).
DEFAULTS = {
    'kuhn': dict(horizon='d1', iterations=256, check=16, rounds_per_row=8, warmup_rows=None, move_budget_ns=2e9),
    'kuhn13': dict(horizon='d1', iterations=256, check=16, rounds_per_row=8, warmup_rows=None, move_budget_ns=2e10),
    'leduc': dict(horizon='round', iterations=256, check=16, rounds_per_row=32, warmup_rows=None, move_budget_ns=6e10),
    'ld6': dict(horizon='d2', iterations=32, check=4, rounds_per_row=1, warmup_rows=None, move_budget_ns=6e11),
    'lp13': dict(horizon='round', iterations=256, check=16, rounds_per_row=8, warmup_rows=None, move_budget_ns=6e11),
}
TAU = 1e-2
PARITY_LIMIT = 1e-8
BUDGET_UNIT = 'one search invocation at a public decision (move_ns per invocation; cumulative work in the rows)'
INFERENCE = dict(path='numpy-float64-incremental', native_cpp=False, backend='IncrementalNNUE (NumPy, float64)',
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


def extension_pin(revision, root=ROOT):
    """The extension engine for EXTENSION_GAMES: `revision` must be a commit whose cpp/ tree is ENGINE_REF's (the
    pinned core) and whose cpp-ext/ tree is this checkout's (clean); the built negamix_search_ext must be newer than
    the extension sources and the pinned binding it is generated from."""
    git = ['git', '-C', str(root)]
    try:
        tree = lambda ref, path: subprocess.run(git + ['rev-parse', f'{ref}:{path}'], capture_output=True, text=True,
                                                check=True).stdout.strip()
        core, ext = tree(revision, 'cpp'), tree(revision, 'cpp-ext')
        dirty = subprocess.run(git + ['diff', '--name-only', revision, '--', 'cpp', 'cpp-ext'], capture_output=True,
                               text=True, check=True).stdout.split()
        untracked = subprocess.run(git + ['ls-files', '--others', '--exclude-standard', '--', 'cpp', 'cpp-ext'],
                                   capture_output=True, text=True, check=True).stdout.split()
        sources = subprocess.run(git + ['ls-files', '--', 'cpp-ext/include/negamix_ext/games', 'cpp-ext/cmake',
                                        'cpp/python/search_module.cpp', 'cpp/include'],   # the module's inputs
                                 capture_output=True, text=True, check=True).stdout.split()
        commit = subprocess.run(git + ['rev-parse', f'{revision}^{{commit}}'], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise Refusal(f'extension pin {revision} cannot be verified: {error}') from error
    if core != tree(ENGINE_REF, 'cpp'):
        raise Refusal(f'revision {revision} does not carry the pinned core {ENGINE_REF[:7]}')
    if dirty or untracked:
        raise Refusal(f'engine or extension files differ from {revision}: {sorted(dirty + untracked)}')
    sys.path.insert(0, str(root/'cpp-ext'/'build'))
    import negamix_search_ext
    built = Path(negamix_search_ext.__file__).stat().st_mtime
    if built < max((root/p).stat().st_mtime for p in sources if (root/p).is_file()):
        raise Refusal('the extension search module is older than its sources: rebuild cpp-ext/')
    version = re.search(r'project\(negamix_ext VERSION ([0-9.]+)', (root/'cpp-ext'/'CMakeLists.txt').read_text()).group(1)
    return negamix_search_ext, dict(revision=commit, core_cpp_tree=core, extension_tree=ext, extension_version=version,
                                    module=str(negamix_search_ext.__file__),
                                    module_sha256=digest(negamix_search_ext.__file__))


class ExportChart:
    """The chart attributes the engine's evaluator reads, from an export (games without a chart in this repository's
    training code, e.g. LP13); identity with the native engine is checked separately (`native_identity`)."""

    def __init__(self, export):
        meta = json.loads(str(export['meta']))
        for key in ('row_obs', 'row_rank', 'seat', 'parent', 'depth', 'legal', 'chance'):
            setattr(self, key, export[key])
        self.scale = float(meta['scale'])
        self.channels, self.width = int(meta['types']), int(meta['actions'])
        self.levels = [np.flatnonzero(self.depth == d) for d in range(int(self.depth.max()) + 1)]
        self.game = type('Tree', (), {'counts': export['counts']})()
        self.independent_chance = bool(meta['independent_chance'])
        if 'chance_factors_0' in export.files:
            self.chance_factors = (export['chance_factors_0'], export['chance_factors_1'])


def native_identity(module, native, export):
    """The native engine's information sets (public state, channel), action counts and seats equal the checkpoint
    chart's rows."""
    info = module.game_info(native)
    groups = np.asarray(info['groups'])
    same = (np.array_equal(groups[:, 0], export['row_obs']) and np.array_equal(groups[:, 1], export['row_rank'])
            and np.array_equal(np.asarray(info['counts']), export['counts'])
            and np.array_equal(np.asarray(info['seats']), export['seat'][export['row_obs']]))
    if not same:
        raise Refusal('the native engine information sets differ from the checkpoint chart')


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


class NativeIncrementalNNUE(IncrementalNNUE):
    """The same model evaluated by the extension's native C++ inference (cpp-ext negamix_ext_inference::Nnue,
    module negamix_ext_cpp.NativeNNUE): incremental accumulators and the dense layers in C++, float64. Valid for
    performance comparisons of inference; correctness certification uses the NumPy path, against which it is tested."""

    def __init__(self, export):
        self.meta = json.loads(str(export['meta']))
        self.w = {k: export[f'w:{k}'] for k in export['weight_names']}
        self.T, self.A = self.meta['types'], self.meta['actions']
        self.joint_input, self.independent = self.meta['joint_input'], self.meta['independent_chance']
        sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
        import negamix_ext_cpp
        self.native = negamix_ext_cpp.NativeNNUE(
            {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in self.w.items()},
            export['feature_indices'].astype(np.int64), export['feature_offsets'].astype(np.int64),
            export['parent'][:, 0].astype(np.int64), export['depth'].astype(np.int64), self.T, self.A,
            self.joint_input, self.independent)
        self.acc = self.native.accumulators()
        self.updates = int(self.native.updates)
        self.module = str(negamix_ext_cpp.__file__)

    def forward(self, obs, ranges, compat, type_mask, legal):
        obs = np.asarray(obs, dtype=np.int64)
        compat = tuple(np.ascontiguousarray(c, dtype=np.float64) for c in compat) if isinstance(compat, tuple) \
            else np.ascontiguousarray(compat, dtype=np.float64)
        return self.native.forward(obs, np.ascontiguousarray(ranges, dtype=np.float64), compat,
                                   np.ascontiguousarray(type_mask, dtype=bool), np.ascontiguousarray(legal, dtype=bool))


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


def inference_provenance(backend):
    if backend == 'numpy':
        return dict(INFERENCE)
    sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
    import negamix_ext_cpp
    return dict(path='cpp-float64-incremental', native_cpp=True, backend='negamix_ext_cpp.NativeNNUE (C++, float64)',
                module=str(negamix_ext_cpp.__file__), module_sha256=digest(negamix_ext_cpp.__file__),
                verified_against="the controller's PyTorch full recompute and the NumPy incremental path",
                valid_for='native performance comparisons of inference; certification relies on the same exact gates')


def cross_parity(a, b, export):
    """Maximum absolute differences between two inference implementations on the export's probes."""
    mask, legal = export['type_mask'], export['legal']
    obs = np.arange(len(mask))
    compat = ((export['chance_factors_0'], export['chance_factors_1']) if 'chance_factors_0' in export.files
              else export['chance'])
    out = dict(accumulator_max_abs=float(np.abs(np.asarray(a.acc) - np.asarray(b.acc)).max()), policy_max_abs=0.,
               value_max_abs=0.)
    for r in export['probes']:
        va, pa = a.forward(obs, r, compat, mask, legal)
        vb, pb = b.forward(obs, r, compat, mask, legal)
        out['policy_max_abs'] = max(out['policy_max_abs'], float(np.abs(pa - pb).max()))
        out['value_max_abs'] = max(out['value_max_abs'], float((np.abs(va - vb)*mask).max()))
    return out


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
def engine_network(export, native, module=None, backend='numpy'):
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
    if module is not None:
        native_identity(module, native, export)
    if native in EXTENSION_GAMES:
        game = ExportChart(export)
    else:
        game = NNUELoop(Experiment(**cfg), Setup(**setup)).game
    checks = {} if native in EXTENSION_GAMES else dict(row_obs=game.row_obs, row_rank=game.row_rank, seat=game.seat, parent=game.parent, depth=game.depth,
                  legal=game.legal, chance=game.chance, counts=np.asarray(game.game.counts),
                  feature_indices=game.features.indices.numpy(), feature_offsets=game.features.offsets.numpy())
    for key, value in checks.items():
        ref = export[key]
        if np.shape(value) != ref.shape or not np.array_equal(np.asarray(value), ref):
            raise Refusal(f'chart field {key} differs between the engine and the checkpoint')
    if native not in EXTENSION_GAMES and (float(game.scale) != meta['scale']
                                          or len(game.features.vocabulary) != int(export['vocabulary'])):
        raise Refusal('chart scale or feature vocabulary differs')
    if backend not in ('numpy', 'cpp'):
        raise Refusal(f'unknown inference backend {backend}')
    model = NativeIncrementalNNUE(export) if backend == 'cpp' else IncrementalNNUE(export)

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


def trial(ns, native, net, conf, rows, mode='root'):
    """Rows of one seed. A row is one search invocation at the root public decision (`rounds_per_row` outer rounds
    and the deployment); in 'resolve' mode the deployment adds one invocation per frontier public decision at the
    ranges the root's prefix induces (decision_search.DecisionSearch, network candidate first, exact acceptance).
    move_ns is the longest single invocation of the row (the per-decision budget applies to it); cumulative_* keys
    add up all work so far."""
    from neural_boundary import Provider
    adaptive = dict(rule=0, low=conf['check'], check=conf['check'], tolerance=TAU, commitments=True, neural=True,
                    forget=True)
    search = ns.Search(native, 'materialized', conf['horizon'], 'nested', nested_iterations=conf['iterations'],
                       adaptive=adaptive)
    search.set_neural(Provider(net, search))
    decisions = None
    if mode == 'resolve':
        from decision_search import DecisionSearch
        decisions = DecisionSearch(ns, native, conf['horizon'], TAU, conf['iterations'], conf['check'], network=net)
    elif mode != 'root':
        raise Refusal(f'unknown decision mode {mode}')
    before = {k: 0 for k in COUNTERS}
    evaluated = 0
    total_ns = 0
    cumulative = dict(public_expansions=0, private_histories=0, regret_updates=0, nnue_evaluations=0, interventions=0)
    served = public_decisions(ns, native)
    out = []
    for fit in range(1, rows + 1):
        t0 = time.perf_counter_ns()
        search.advance(conf['rounds_per_row'])
        profile = search.stitch_accumulated()
        root_ns = time.perf_counter_ns() - t0
        w = search.work()
        d = {k: w[k] - before[k] for k in COUNTERS}
        before = {k: w[k] for k in COUNTERS}
        nnue = net.states_evaluated - evaluated
        extra = dict(histories=0, interventions=0, nnue=0)
        invocation_ns = [root_ns]
        statuses = {}
        if decisions is not None:
            nnue0 = net.states_evaluated
            profile, records = decisions.deploy(profile)
            for r in records:
                invocation_ns.append(r['ns'])
                extra['histories'] += r['histories']
                extra['interventions'] += r['intervention']
                statuses[r['status']] = statuses.get(r['status'], 0) + 1
            extra['nnue'] = net.states_evaluated - nnue0
            nnue = net.states_evaluated - evaluated
        evaluated = net.states_evaluated
        row_ns = sum(invocation_ns)
        total_ns += row_ns
        mem = search.memory()
        persistent = mem['strategic'] + mem['continuation_average'] + mem['blueprint'] + mem['replay_log']
        row = dict(
            fit=fit, rounds=fit*conf['rounds_per_row'], exact_deployed=float(ns.exploit(native, profile)),
            move_ns=int(max(invocation_ns)),
            public_expansions=int(d['boundary_requests'] + len(invocation_ns) - 1),
            private_histories=int(d['histories'] + d['nested_histories'] + d['provisional_histories']
                                  + d['continuation_histories'] + extra['histories']),
            regret_updates=int(d['rows_updated'] + d['nested_rows_updated']),
            nnue_evaluations=int(nnue),
            peak_bytes=int(sum(mem.values()) + net.parameter_bytes() + net.workspace_bytes(max(net.max_states, 1))),
            persistent_bytes=int(persistent),
            interventions=int(d['neural_candidates'] - d['neural_accepted'] + extra['interventions']),
            decision_mode=mode, invocations=len(invocation_ns), root_ns=int(root_ns), row_ns=int(row_ns),
            decisions_searched=len(invocation_ns), public_decisions_served=served, decision_status=statuses,
            cumulative_ns=int(total_ns), load=list(os.getloadavg()))
        for k in cumulative:
            cumulative[k] += row[k]
            row[f'cumulative_{k}'] = int(cumulative[k])
        out.append(row)
    return out


def public_decisions(ns, native):
    """Public decision states of the game (each gets its deployed policy from the root invocation)."""
    info = ns.game_info(native)
    return int(len({int(g[0]) for g in np.asarray(info['groups'])}))


def configuration(native):
    conf = dict(DEFAULTS[native])
    contract = dict(CONTRACT)
    path = os.environ.get('NEGAMIX_S0_CONFIG')
    if path:
        data = json.loads(Path(path).read_text())
        conf.update(data.get(native, {}))
        contract.update(data.get('contract', {}))
    if conf.get('warmup_rows') is not None:
        contract['warmup_rows'] = conf['warmup_rows']
    return conf, contract


def engine_for(plan, native):
    """The search module and engine provenance for the plan's game, or a Refusal."""
    if native in EXTENSION_GAMES:
        if plan['s8_revision'] == ENGINE_REF:
            raise Refusal(f"{plan['game']} runs on the extension engine; the plan pins only the core {ENGINE_REF[:7]} "
                          '(integration-dependent: #105 has no per-game engine pin yet, open question 7)')
        ns, core = engine_pin()
        module, ext = extension_pin(plan['s8_revision'])
        return module, dict(core=core, extension=ext, search_module='negamix_search_ext', engine_revision=ext['revision'])
    if plan['s8_revision'] != ENGINE_REF:
        raise Refusal(f"plan pins engine {plan['s8_revision']}, this adapter runs {ENGINE_REF}")
    ns, core = engine_pin()
    return ns, dict(core=core, extension=None, search_module='negamix_search', engine_revision=ENGINE_REF)


def run(plan_path, result_path):
    plan = read_plan(plan_path)
    native = NATIVE.get(plan['game'])
    if native is None:
        raise Refusal(f"game {plan['game']} has no native rules in engine {ENGINE_REF[:7]}")
    ns, engine = engine_for(plan, native)
    controller = controller_training(plan)
    conf, contract = configuration(native)
    rows = plan['window'] + (contract['warmup_rows'] if contract['warmup_rows'] is not None else plan['window'])
    trials, parities, exports = {}, [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for seed in plan['seeds']:
            path = checkpoint_path(plan, seed)
            out = Path(tmp)/f'{seed}.npz'
            subprocess.run([sys.executable, '-I', str(Path(__file__).with_name('s0_export.py')), str(controller),
                            str(path), str(out)], check=True)
            with np.load(out, allow_pickle=False) as data:
                export = Export({k: data[k] for k in data.files})
            net, model = engine_network(export, native, ns, contract['inference_backend'])
            p = parity(model, export)
            if contract['inference_backend'] == 'cpp':      # the native path against the verified NumPy path too
                p['cpp_vs_numpy'] = cross_parity(model, IncrementalNNUE(export), export)
            units = max(abs(float(ns.exploit(native, export['test_uniform'])) - float(export['exploit_uniform'])),
                        abs(float(ns.exploit(native, export['test_dirichlet'])) - float(export['exploit_dirichlet'])))
            p['exploit_units_max_abs'] = units
            if units > 1e-12:
                raise Refusal(f'exploitability units differ between the engine and the checkpoint chart ({units:.3g})')
            parities.append(p)
            exports[str(seed)] = dict(checkpoint=plan['checkpoints'][str(seed)],
                                      controller_revision=json.loads(str(export['meta']))['controller_revision'])
            trials[str(seed)] = trial(ns, native, net, conf, rows, contract['decision_mode'])
    worst = {k: max(p[k] for p in parities) for k in ('policy_max_abs', 'value_max_abs', 'incremental_accumulator_max_abs')}
    result = dict(
        request_id=identifier(plan), engine_revision=plan['s8_revision'], backend='native-c++', range_mode='explicit',
        optimizer='pdcfr+', parity=dict(worst, limit=PARITY_LIMIT, per_seed=parities),
        move_budget_ns=float(conf['move_budget_ns']),
        budget=dict(move_budget_ns=float(conf['move_budget_ns']), status='provisional', applies_to=BUDGET_UNIT,
                    declared_by=contract['budget_declared_by'],
                    per_decision='move_ns = longest single invocation of the row',
                    cumulative='cumulative_* keys and cumulative_ns: all work so far'),
        contract=dict(contract, provisional=True, pending='#105 questions 1, 2, 3 and 7'),
        inference=inference_provenance(contract['inference_backend']), engine=engine,
        trials=trials, game=plan['game'], native_game=native, configuration=conf, tau=TAU, engine_pin=engine['core'],
        checkpoints=exports, peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        semantics=dict(
            fit='consecutive deployment index: row k is the deployed profile after k*rounds_per_row outer rounds',
            exact_deployed='exact exploitability of the deployed full-game profile, chart units',
            move_ns=('the longest single search invocation of the row: the root invocation (its outer rounds, with '
                     'exact checks and corrections, and the deployment) or, in resolve mode, one frontier decision '
                     'invocation; the per-public-decision budget applies to it'),
            decisions=('root mode: one invocation at the root serves every public decision; resolve mode: plus one '
                       'invocation per frontier public decision at explicit ranges'),
            cumulative='cumulative_* keys: work summed over the rows so far (cumulative_ns: wall time of all invocations)',
            public_expansions='boundary public states evaluated (continuations expanded) plus decision invocations',
            private_histories='histories visited by the prefix, nested, provisional, continuation and decision passes',
            regret_updates='information-set rows updated (prefix and nested PDCFR+)',
            nnue_evaluations='public states evaluated by the network',
            peak_bytes='engine-accounted bytes (Search.memory) + network parameters + largest inference workspace',
            persistent_bytes='strategic state kept between rows: prefix tables, continuation averages, blueprint, log',
            interventions='network candidates rejected by the exact check (each replaced by an exact correction)'))
    if not all(math.isfinite(v) for v in worst.values()):
        raise Refusal('non-finite parity')
    write(result_path, result)
    return result


def refused(plan_path, result_path, error):
    """Question 1 (provisional): with on_refusal = 'blocked' a RESULT is written that the controller's checks turn
    into Blocked (backend 'none'), carrying the refusal reason; with 'exit' (default) nothing is written."""
    _, contract = configuration('kuhn')
    if contract['on_refusal'] != 'blocked':
        return False
    try:
        plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
        request = identifier(plan)
    except (OSError, ValueError):
        return False
    write(result_path, dict(request_id=request, engine_revision=plan.get('s8_revision'), backend='none',
                            status='Blocked', reason=str(error), contract=dict(contract, provisional=True)))
    return True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print('usage: native_s0_driver.py PLAN RESULT', file=sys.stderr)
        return 2
    try:
        run(*argv)
    except Refusal as error:
        print(f'native S0 adapter refused: {error}', file=sys.stderr)
        return 0 if refused(*argv, error) else 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
