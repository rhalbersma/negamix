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
  1. Engine pin. The native engine is the balanced depth-limited depth-first PDCFR+ search of
     `claude/native-search-s7` at ENGINE_REF (= the controller's S8_REF). The adapter lives in newer commits but never
     changes the engine. Source equality: every ENGINE_PATHS file must be identical to ENGINE_REF in this checkout.
     Binary: the module's SHA-256 is recorded (and must equal a configured `binary_sha256` pin when one is given),
     its build tree must be configured from this checkout's sources with a build graph that is up to date (ninja dry
     run), and the toolchain and build inputs are recorded. The modification time is kept only as a sanity check.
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
Exit codes (#105, agreed in comment 7386363357):
  0  RESULT written; it was validated against the request before the atomic write.
  2  usage error.
  3  documented refusal (`Refusal`: unsupported game, wrong pin, failed precondition, ...). The controller maps it to
     Blocked. The reason is machine-readable: one JSON line on stderr and RESULT + '.refusal.json'. No RESULT.
  4  unexpected internal error (any other exception): JSON line on stderr, no RESULT.
  5  the report this run produced does not validate against the request (malformed): JSON line on stderr, no RESULT.
A timeout is the controller's (subprocess timeout) and leaves no RESULT. RESULT is never written unless it validates,
so no malformed or stale report is cached under the plan's identifier.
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
# The contract as agreed on #105 (Codex, comment 7386363357). NEGAMIX_S0_CONFIG may set these under "contract" for
# smoke tests; RESULT records the values used.
CONTRACT = dict(
    rows_before_window=None,      # reported trajectory rows before the gate window (None = one window); part of the
                                  #   full trajectory, charged like every row; not strategic warm-up
    warmup_rounds=0,              # strategic warm-up rounds before row 1 (0 = the cold-start reference); charged
    inference_backend='numpy',    # NumPy for correctness certification; 'cpp' (native) for performance runs
    decision_mode='root',         # 'root' (one invocation serves every decision) | 'resolve' (plus one per frontier
                                  #   public decision, explicit ranges)
    extension_pin='plan',         # the plan must pin an extension revision for extension games
    binary_sha256=None,           # optional {module file name: sha256} pins of the built modules
)
SOURCE = 'agreed on #105 (Codex, comment 7386363357); PLAN decision_budget is a proposal (no controller key yet)'
PLAN_KEYS = {'game', 'parent', 'target', 's8_revision', 'workspace', 'seats', 'seeds', 'window', 'checkpoints'}
# PROPOSAL (not yet read by the controller): the versioned per-public-decision budget, declared in PLAN by the
# controller and echoed in RESULT. Without it the driver configuration's move_budget_ns is used and RESULT marks the
# budget as a smoke-test override that cannot certify.
OPTIONAL_PLAN_KEYS = {'decision_budget'}
BUDGET_VERSION = 1
EXIT_OK, EXIT_USAGE, EXIT_REFUSED, EXIT_INTERNAL, EXIT_INVALID = 0, 2, 3, 4, 5
WORK_KEYS = ('move_ns', 'public_expansions', 'private_histories', 'regret_updates', 'nnue_evaluations', 'peak_bytes',
             'persistent_bytes', 'interventions')
# Search configuration per native game (declared before any run; overridable with NEGAMIX_S0_CONFIG=<json file>).
DEFAULTS = {
    'kuhn': dict(horizon='d1', iterations=256, check=16, rounds_per_row=8, move_budget_ns=2e9),
    'kuhn13': dict(horizon='d1', iterations=256, check=16, rounds_per_row=8, move_budget_ns=2e10),
    'leduc': dict(horizon='round', iterations=256, check=16, rounds_per_row=32, move_budget_ns=6e10),
    'ld6': dict(horizon='d2', iterations=32, check=4, rounds_per_row=1, move_budget_ns=6e11),
    'lp13': dict(horizon='round', iterations=256, check=16, rounds_per_row=8, move_budget_ns=6e11),
}
TAU = 1e-2
PARITY_LIMIT = 1e-8
BUDGET_UNIT = 'one search invocation at a public decision (move_ns per invocation; cumulative work in the rows)'
STAKES = dict(ordinary_cash_units=.5, mia_cash_units=1., bb_in_cash_units=.5,
              chart='exact_deployed and move budgets are in the chart units of the checkpoint (target: units_per_milli)')
INFERENCE = dict(path='numpy-float64-incremental', native_cpp=False, backend='IncrementalNNUE (NumPy, float64)',
                 verified_against="the controller's PyTorch full recompute (parity block)",
                 valid_for='correctness certification; native performance comparisons require native C++ inference')


class Refusal(RuntimeError):
    """A documented refusal: exit code 3, no RESULT."""


class InvalidReport(RuntimeError):
    """The report produced does not validate against the request: exit code 5, no RESULT."""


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
    if not PLAN_KEYS <= set(plan) <= PLAN_KEYS | OPTIONAL_PLAN_KEYS:
        raise Refusal(f'plan keys {sorted(plan)} differ from the contract {sorted(PLAN_KEYS)} '
                      f'(optional: {sorted(OPTIONAL_PLAN_KEYS)})')
    if 'decision_budget' in plan:
        b = plan['decision_budget']
        if (not isinstance(b, dict) or b.get('version') != BUDGET_VERSION
                or not isinstance(b.get('move_budget_ns'), (int, float)) or not math.isfinite(b['move_budget_ns'])
                or not b['move_budget_ns'] > 0):
            raise Refusal(f'plan decision_budget must be {{"version": {BUDGET_VERSION}, "move_budget_ns": <finite > 0>, '
                          '...}')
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
def cmake_value(cache, key):
    m = re.search(rf'^{re.escape(key)}(?::[A-Z]+)?=(.*)$', cache, re.M)
    return m.group(1) if m else None


def build_evidence(module_file, sources, pins=None):
    """Binary provenance of a built module: SHA-256 (checked against `pins` when given), the build tree it lives in,
    which must be configured from `sources` (this checkout) and whose build graph must be up to date for the
    module's target (ninja dry run), and the toolchain and build inputs. Returns the evidence or refuses."""
    module_file = Path(module_file)
    sha = digest(module_file)
    name = module_file.name.split('.')[0]
    if pins and name in pins and pins[name] != sha:
        raise Refusal(f'binary {module_file.name} sha256 {sha[:12]} differs from the pinned {str(pins[name])[:12]}')
    build = module_file.parent
    cache_file = build/'CMakeCache.txt'
    if not cache_file.is_file():
        raise Refusal(f'no CMake build tree for {module_file.name}: binary provenance cannot be verified')
    cache = cache_file.read_text(errors='replace')
    home = cmake_value(cache, 'CMAKE_HOME_DIRECTORY')
    if home is None or Path(home).resolve() != Path(sources).resolve():
        raise Refusal(f'{module_file.name} was configured from {home}, not from {sources}')
    compiler = {}
    for f in sorted(build.glob('CMakeFiles/*/CMakeCXXCompiler.cmake')):
        text = f.read_text(errors='replace')
        for key in ('CMAKE_CXX_COMPILER_ID', 'CMAKE_CXX_COMPILER_VERSION'):
            m = re.search(rf'set\({key} "([^"]*)"\)', text)
            if m:
                compiler[key] = m.group(1)
    up_to_date = 'unchecked (no ninja)'
    if cmake_value(cache, 'CMAKE_GENERATOR') == 'Ninja':
        try:
            dry = subprocess.run(['ninja', '-C', str(build), '-n', name], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            dry = None
        if dry is not None:
            if dry.returncode != 0 or 'no work to do' not in dry.stdout:
                raise Refusal(f'the build graph of {module_file.name} is not up to date with its inputs: rebuild')
            up_to_date = True
    import numpy
    return dict(module=str(module_file), sha256=sha, pinned=bool(pins and name in pins), build_tree=str(build),
                configured_from=home, build_graph_up_to_date=up_to_date,
                toolchain=dict(compiler, CMAKE_CXX_COMPILER=cmake_value(cache, 'CMAKE_CXX_COMPILER'),
                               CMAKE_BUILD_TYPE=cmake_value(cache, 'CMAKE_BUILD_TYPE'),
                               CMAKE_CXX_FLAGS=cmake_value(cache, 'CMAKE_CXX_FLAGS'),
                               CMAKE_CXX_FLAGS_RELEASE=cmake_value(cache, 'CMAKE_CXX_FLAGS_RELEASE'),
                               CMAKE_GENERATOR=cmake_value(cache, 'CMAKE_GENERATOR'),
                               Python_EXECUTABLE=cmake_value(cache, 'Python_EXECUTABLE'),
                               python=sys.version.split()[0], numpy=numpy.__version__))


def adapter_provenance(root=ROOT):
    """The adapter commit and the SHA-256 of the adapter's own files (they live outside the engine pin)."""
    git = ['git', '-C', str(root)]
    files = ('training/native_s0_driver.py', 'training/s0_export.py', 'training/decision_search.py')
    head = subprocess.run(git + ['rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(git + ['status', '--porcelain', '--', *files], capture_output=True, text=True).stdout.split('\n')
    return dict(commit=head, files={f: digest(root/f) for f in files if (root/f).is_file()},
                modified_since_commit=[line[3:] for line in dirty if line.strip()])


def engine_pin(root=ROOT, pins=None):
    """Source equality with ENGINE_REF for every engine path, then the binary evidence (`build_evidence`); the
    modification time is kept only as a sanity check. Returns the module and the evidence."""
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
    if built < newest:                  # sanity only: timestamps alone carry little provenance
        raise Refusal('the native extension is older than the engine sources: rebuild cpp/')
    binary = build_evidence(ns.__file__, root/'cpp', pins)
    return ns, dict(head=head, engine_ref=ENGINE_REF, cpp_tree=tree, source_equal=True, extension=str(ns.__file__),
                    extension_sha256=binary['sha256'], binary=binary)


def extension_pin(revision, root=ROOT, pins=None):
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
    if built < max((root/p).stat().st_mtime for p in sources if (root/p).is_file()):   # sanity only
        raise Refusal('the extension search module is older than its sources: rebuild cpp-ext/')
    binary = build_evidence(negamix_search_ext.__file__, root/'cpp-ext', pins)
    version = re.search(r'project\(negamix_ext VERSION ([0-9.]+)', (root/'cpp-ext'/'CMakeLists.txt').read_text()).group(1)
    return negamix_search_ext, dict(revision=commit, core_cpp_tree=core, extension_tree=ext, extension_version=version,
                                    source_equal=True, module=str(negamix_search_ext.__file__),
                                    module_sha256=binary['sha256'], binary=binary)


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


INFERENCE_RANGE_MODE = 'explicit: raw per-channel ranges, normalized per seat on compatible types (FrozenNetwork)'


def inference_provenance(backend, pins=None):
    """The inference backend, recorded independently of the search backend."""
    if backend == 'numpy':
        import numpy
        return dict(INFERENCE, kind='numpy', numeric_precision='float64', range_mode=INFERENCE_RANGE_MODE,
                    adapter=dict(implementation='IncrementalNNUE in training/native_s0_driver.py',
                                 sha256=digest(ROOT/'training'/'native_s0_driver.py')),
                    binary=dict(kind='none: Python and NumPy', python=sys.version.split()[0], numpy=numpy.__version__))
    sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
    import negamix_ext_cpp
    binary = build_evidence(negamix_ext_cpp.__file__, ROOT/'cpp-ext', pins)
    return dict(path='cpp-float64-incremental', native_cpp=True, backend='negamix_ext_cpp.NativeNNUE (C++, float64)',
                kind='cpp', numeric_precision='float64', range_mode=INFERENCE_RANGE_MODE,
                adapter=dict(implementation='NativeNNUE via training/native_s0_driver.py',
                             sha256=digest(ROOT/'training'/'native_s0_driver.py')),
                module=str(negamix_ext_cpp.__file__), module_sha256=binary['sha256'], binary=binary,
                verified_against="the controller's PyTorch full recompute and the NumPy incremental path",
                valid_for='native performance comparisons of inference; certification relies on the same exact gates')


def search_provenance(engine):
    """The search backend, recorded independently of the inference backend."""
    module = engine['extension']['binary'] if engine['extension'] else engine['core']['binary']
    return dict(kind='native-c++', engine='balanced depth-limited depth-first PDCFR+ (S4 fixed rule, exact acceptance)',
                search_module=engine['search_module'], numeric_precision='float64',
                range_mode='explicit: exact typed ranges at every boundary', engine_revision=engine['engine_revision'],
                adapter=adapter_provenance(), binary=module)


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
COUNTERS = ('histories', 'nested_histories', 'provisional_histories', 'continuation_histories', 'boundary_histories',
            'provisional_evaluations', 'rows_updated',
            'nested_rows_updated', 'boundary_requests', 'neural_candidates', 'neural_accepted')


def commitment_histories(d):
    """S5b commitment passes, which no engine Work field counts: with commitments on, every boundary request runs one
    typed best response over its continuation forest (evaluators.hpp, NestedEquilibrium::accumulate ->
    opponent_values). Under this driver's configuration every request gets exactly one candidate check (two passes
    over the same forest), so the commitment passes are provisional_histories / 2 (P1 audit, #112 524684f). Refuses
    (InvalidReport) when that structure does not hold."""
    requests = d['boundary_requests']
    if not d['provisional_evaluations'] == d['neural_candidates'] == requests or d['provisional_histories'] % 2:
        raise InvalidReport(f"commitment accounting: {requests} boundary requests, {d['neural_candidates']} candidates, "
                            f"{d['provisional_evaluations']} provisional evaluations; needs one candidate check per request")
    return d['provisional_histories'] // 2


def trial(ns, native, net, conf, rows, mode='root', warmup_rounds=0):
    """Rows of one seed. A row is one search invocation at the root public decision (`rounds_per_row` outer rounds
    and the deployment); in 'resolve' mode the deployment adds one invocation per frontier public decision at the
    ranges the root's prefix induces (decision_search.DecisionSearch, network candidate first, exact acceptance).
    move_ns is the longest single invocation of the row (the per-decision budget applies to it); in resolve mode each
    frontier invocation is charged its own time plus the whole entry-range evaluation of the row (computed once for all
    frontier states: an upper bound on any one decision's share), and row_ns counts that evaluation once. cumulative_*
    keys add up all work so far."""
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
    warmup = dict(rounds=int(warmup_rounds), ns=0, private_histories=0, regret_updates=0, nnue_evaluations=0)
    if warmup_rounds:                       # declared strategic warm-up: run, then charged to the cumulative counters
        t0 = time.perf_counter_ns()
        search.advance(int(warmup_rounds))
        warmup['ns'] = time.perf_counter_ns() - t0
        w = search.work()
        warmup['private_histories'] = int(w['histories'] + w['nested_histories'] + w['provisional_histories']
                                          + w['continuation_histories'] + w['boundary_histories']
                                          + commitment_histories(w))
        warmup['regret_updates'] = int(w['rows_updated'] + w['nested_rows_updated'])
        warmup['nnue_evaluations'] = int(net.states_evaluated)
        before = {k: w[k] for k in COUNTERS}
        evaluated = net.states_evaluated
        total_ns = warmup['ns']
        for k in ('private_histories', 'regret_updates', 'nnue_evaluations'):
            cumulative[k] = warmup[k]
    served = public_decisions(ns, native)
    out = []
    for fit in range(1, rows + 1):
        t0 = time.perf_counter_ns()
        search.advance(conf['rounds_per_row'])
        t1 = time.perf_counter_ns()
        profile = search.stitch_accumulated()
        root_ns = time.perf_counter_ns() - t0
        search_ns, stitch_ns = t1 - t0, root_ns - (t1 - t0)
        w = search.work()
        d = {k: w[k] - before[k] for k in COUNTERS}
        before = {k: w[k] for k in COUNTERS}
        nnue = net.states_evaluated - evaluated
        extra = dict(histories=0, interventions=0, nnue=0, rows_updated=0, entry_ns=0, entry_histories=0)
        invocation_ns = [root_ns]          # each invocation's own time
        charged_ns = [root_ns]             # each decision's charged time (resolve: + the entry-range evaluation)
        statuses = {}
        if decisions is not None:
            nnue0 = net.states_evaluated
            profile, records = decisions.deploy(profile)
            extra['entry_ns'] = decisions.entry_cost['ns']
            extra['entry_histories'] = decisions.entry_cost['histories']
            extra['histories'] += extra['entry_histories']
            for r in records:
                invocation_ns.append(r['ns'])
                charged_ns.append(r['ns'] + extra['entry_ns'])
                extra['histories'] += r['histories']
                extra['rows_updated'] += r['rows_updated']
                extra['interventions'] += r['intervention']
                statuses[r['status']] = statuses.get(r['status'], 0) + 1
            extra['nnue'] = net.states_evaluated - nnue0
            nnue = net.states_evaluated - evaluated
        evaluated = net.states_evaluated
        row_ns = sum(invocation_ns) + extra['entry_ns']
        total_ns += row_ns
        mem = search.memory()
        persistent = mem['strategic'] + mem['continuation_average'] + mem['blueprint'] + mem['replay_log']
        t2 = time.perf_counter_ns()
        exact = float(ns.exploit(native, profile))       # offline exact score: itemized, not decision cost
        score_ns = time.perf_counter_ns() - t2
        row = dict(
            fit=fit, rounds=warmup['rounds'] + fit*conf['rounds_per_row'], exact_deployed=exact,
            move_ns=int(max(charged_ns)), search_ns=int(search_ns), stitch_ns=int(stitch_ns),
            score_ns=int(score_ns),
            public_expansions=int(d['boundary_requests'] + len(invocation_ns) - 1),
            private_histories=int(d['histories'] + d['nested_histories'] + d['provisional_histories']
                                  + d['continuation_histories'] + d['boundary_histories'] + commitment_histories(d)
                                  + extra['histories']),
            boundary_histories=int(d['boundary_histories']),
            commitment_histories=int(commitment_histories(d)),
            native_work_delta={k: int(v) for k, v in d.items()},
            regret_updates=int(d['rows_updated'] + d['nested_rows_updated'] + extra['rows_updated']),
            nnue_evaluations=int(nnue),
            peak_bytes=int(sum(mem.values()) + net.parameter_bytes() + net.workspace_bytes(max(net.max_states, 1))),
            persistent_bytes=int(persistent),
            interventions=int(d['neural_candidates'] - d['neural_accepted'] + extra['interventions']),
            decision_mode=mode, invocations=len(invocation_ns), root_ns=int(root_ns), row_ns=int(row_ns),
            entry_ranges_ns=int(extra['entry_ns']), entry_ranges_histories=int(extra['entry_histories']),
            decision_rows_updated=int(extra['rows_updated']),
            decisions_searched=len(invocation_ns), public_decisions_served=served, decision_status=statuses,
            cumulative_ns=int(total_ns), load=list(os.getloadavg()))
        for k in cumulative:
            cumulative[k] += row[k]
            row[f'cumulative_{k}'] = int(cumulative[k])
        out.append(row)
    return out, warmup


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
    if conf.get('rows_before_window') is not None:
        contract['rows_before_window'] = conf['rows_before_window']
    return conf, contract


def engine_for(plan, native, pins=None):
    """The search module and engine provenance for the plan's game, or a Refusal."""
    if native in EXTENSION_GAMES:
        if plan['s8_revision'] == ENGINE_REF:
            raise Refusal(f"{plan['game']} runs on the extension engine; the plan pins only the core {ENGINE_REF[:7]} "
                          '(the #107 extension pin is distinct from the core pin: the plan must pin it)')
        ns, core = engine_pin(pins=pins)
        module, ext = extension_pin(plan['s8_revision'], pins=pins)
        return module, dict(core=core, extension=ext, search_module='negamix_search_ext', engine_revision=ext['revision'])
    if plan['s8_revision'] != ENGINE_REF:
        raise Refusal(f"plan pins engine {plan['s8_revision']}, this adapter runs {ENGINE_REF}")
    ns, core = engine_pin(pins=pins)
    return ns, dict(core=core, extension=None, search_module='negamix_search', engine_revision=ENGINE_REF)


def budget_of(plan, conf):
    """The per-public-decision budget: the PLAN's versioned decision_budget (proposal) when present, else the
    driver configuration's move_budget_ns, marked as a smoke-test override that cannot certify."""
    if 'decision_budget' in plan:
        b = plan['decision_budget']
        return float(b['move_budget_ns']), dict(source='plan', plan_field=b, version=b['version'], certifiable=True,
                                                smoke_override=False)
    return float(conf['move_budget_ns']), dict(source='driver configuration (smoke-test override)', plan_field=None,
                                               version=None, certifiable=False, smoke_override=True)


def validate(result, plan):
    """The report must bind to the request and be complete before it is written; raises InvalidReport otherwise.
    Gate outcomes (parity at most 1e-8, rows within target and budget) are the controller's to judge."""
    problems = []
    for key, want in (('request_id', identifier(plan)), ('engine_revision', plan['s8_revision']),
                      ('backend', 'native-c++'), ('range_mode', 'explicit')):
        if result.get(key) != want:
            problems.append(f'{key} = {result.get(key)!r}, expected {want!r}')
    if result.get('optimizer') not in ('rm+', 'pdcfr+'):
        problems.append('optimizer')
    for k in ('policy_max_abs', 'value_max_abs', 'incremental_accumulator_max_abs'):
        v = result.get('parity', {}).get(k)
        if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            problems.append(f'parity.{k}')
    b = result.get('move_budget_ns')
    if not isinstance(b, (int, float)) or not math.isfinite(b) or not b > 0:
        problems.append('move_budget_ns')
    trials = result.get('trials', {})
    if sorted(trials) != sorted(str(seed) for seed in plan['seeds']):
        problems.append('trials do not cover the plan seeds')
    for seed, rows in trials.items():
        if len(rows) < plan['window'] or [r.get('fit') for r in rows] != list(range(1, len(rows) + 1)):
            problems.append(f'seed {seed}: rows are not a consecutive trajectory covering the window')
        for r in rows:
            for k in WORK_KEYS + ('exact_deployed',):
                v = r.get(k)
                if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                    problems.append(f'seed {seed} fit {r.get("fit")}: {k}')
                    break
    if problems:
        raise InvalidReport('; '.join(problems[:8]))


def run(plan_path, result_path):
    plan = read_plan(plan_path)
    native = NATIVE.get(plan['game'])
    if native is None:
        raise Refusal(f"game {plan['game']} has no native rules in engine {ENGINE_REF[:7]}")
    conf, contract = configuration(native)
    pins = contract.get('binary_sha256')
    ns, engine = engine_for(plan, native, pins)
    controller = controller_training(plan)
    before = contract['rows_before_window'] if contract['rows_before_window'] is not None else plan['window']
    rows = plan['window'] + before
    budget, budget_meta = budget_of(plan, conf)
    trials, parities, exports, warmups = {}, [], {}, {}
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
            trials[str(seed)], warmups[str(seed)] = trial(ns, native, net, conf, rows, contract['decision_mode'],
                                                          contract['warmup_rounds'])
    worst = {k: max(p[k] for p in parities) for k in ('policy_max_abs', 'value_max_abs', 'incremental_accumulator_max_abs')}
    measured = max(r['move_ns'] for group in trials.values() for r in group)
    result = dict(
        request_id=identifier(plan), engine_revision=plan['s8_revision'], backend='native-c++', range_mode='explicit',
        optimizer='pdcfr+', parity=dict(worst, limit=PARITY_LIMIT, per_seed=parities),
        move_budget_ns=budget,
        budget=dict(budget_meta, move_budget_ns=budget, applies_to=BUDGET_UNIT,
                    measured_max_move_ns=int(measured), within_budget=bool(measured <= budget),
                    decision_cost=('search (outer rounds with the exact safety checks and corrections) + stitching of '
                                   'the deployed strategy (+ decision re-searches in resolve mode): move_ns, with '
                                   'search_ns and stitch_ns itemized for the root invocation'),
                    offline_measurement='score_ns: the exact exploitability score of each row, itemized, not charged',
                    certification=('requires the PLAN-declared real budget (source plan); a driver-configuration '
                                   'budget is a smoke-test override')),
        protocol=dict(
            row='one search invocation, then an exact score of the full deployed strategy',
            starting_state=('cold: blueprint current policy, zero regrets, averages and innovation, clock 0'
                            if not contract['warmup_rounds'] else
                            f"after {contract['warmup_rounds']} declared strategic warm-up rounds from cold (charged)"),
            carry_over=('each invocation continues the previous one: prefix PDCFR+ state, continuation averages and '
                        'commitments persist; no stored continuation (forget)'),
            rounds_per_invocation=conf['rounds_per_row'], strategic_warmup_rounds=contract['warmup_rounds'],
            warmup_charged=warmups, cold_start_reference=not contract['warmup_rounds'],
            rows_before_window=before, window=plan['window'], total_rows=rows,
            trajectory='full: every row from fit 1 is reported and charged (cumulative_* include any warm-up)',
            gate=f"paired: the last {plan['window']} consecutive rows of both seeds (the controller's window gate)",
            independent_moves='not part of the trajectory; a separate timing and resource test'),
        contract=dict(contract, source=SOURCE),
        provenance=dict(search_backend=search_provenance(engine),
                        inference_backend=inference_provenance(contract['inference_backend'], pins)),
        inference=inference_provenance(contract['inference_backend'], pins), engine=engine,
        trials=trials, game=plan['game'], native_game=native, configuration=conf, tau=TAU, engine_pin=engine['core'],
        checkpoints=exports, peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        units=STAKES,
        semantics=dict(
            fit='consecutive deployment index: row k is the deployed profile after warm-up + k*rounds_per_row rounds',
            exact_deployed='exact exploitability of the deployed full-game profile, chart units',
            move_ns=('the longest single search invocation of the row: the root invocation (its outer rounds, with '
                     'exact checks and corrections, and the deployment stitch) or, in resolve mode, one frontier '
                     'decision invocation charged with the row\'s whole entry-range evaluation (an upper bound on its share); the '
                     'per-public-decision budget applies to it'),
            entry_ranges_ns=('resolve mode: the fixed-profile evaluation of the frontier entry ranges (once per row, '
                             'construction included); counted once in row_ns and charged to every frontier move_ns'),
            entry_ranges_histories='resolve mode: histories the engine reports for that evaluation (in private_histories)',
            decision_rows_updated='resolve mode: regret rows updated by the frontier decision solves (in regret_updates)',
            search_ns='the root invocation\'s outer rounds (search, exact checks, corrections)',
            stitch_ns='the root invocation\'s deployment stitch',
            score_ns='offline exact exploitability score of the row (not decision cost)',
            decisions=('root mode: one invocation at the root serves every public decision; resolve mode: plus one '
                       'invocation per frontier public decision at explicit ranges'),
            cumulative='cumulative_* keys: work summed over the rows so far, including any declared warm-up',
            public_expansions='boundary public states evaluated (continuations expanded) plus decision invocations',
            private_histories=('histories visited by the prefix, nested, provisional, continuation, boundary-evaluation, '
                               'S5b commitment and decision passes (resolve mode: plus the entry-range evaluation)'),
            native_work_delta=('the root invocation\'s raw native work-counter deltas for the row (search.work()), '
                               'so the aggregates can be reconciled'),
            commitment_histories=('S5b commitment passes (one typed best response per boundary request, counted by no '
                                  'engine Work field; provisional_histories / 2 under this configuration; included in '
                                  'private_histories)'),
            boundary_histories=('histories visited by the boundary evaluations of the root invocation (itemized; '
                                'included in private_histories, as in work_accounting.WORK)'),
            regret_updates='information-set rows updated (prefix and nested PDCFR+, and resolve-mode decision solves)',
            nnue_evaluations='public states evaluated by the network',
            peak_bytes='engine-accounted bytes (Search.memory) + network parameters + largest inference workspace',
            persistent_bytes='strategic state kept between rows: prefix tables, continuation averages, blueprint, log',
            interventions='network candidates rejected by the exact check (each replaced by an exact correction)'))
    if not all(math.isfinite(v) for v in worst.values()):
        raise Refusal('non-finite parity')
    validate(result, plan)
    write(result_path, result)
    return result


def emit(kind, code, error, plan_path=None, result_path=None):
    """Machine-readable outcome on stderr (one JSON line) and, for refusals, RESULT + '.refusal.json'."""
    record = {'s0_driver': kind, 'exit': code, 'reason': str(error), 'type': type(error).__name__}
    try:
        record['request_id'] = identifier(json.loads(Path(plan_path).read_text(encoding='utf-8')))
    except (OSError, ValueError, TypeError):
        pass
    print(json.dumps(record, sort_keys=True), file=sys.stderr)
    if kind == 'refused' and result_path is not None:
        write(Path(str(result_path) + '.refusal.json'), record)
    return code


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print('usage: native_s0_driver.py PLAN RESULT', file=sys.stderr)
        return EXIT_USAGE
    stale = Path(str(argv[1]) + '.refusal.json')
    if stale.exists():
        stale.unlink()
    try:
        run(*argv)
    except Refusal as error:
        return emit('refused', EXIT_REFUSED, error, *argv)
    except InvalidReport as error:
        return emit('invalid-report', EXIT_INVALID, error, *argv)
    except Exception as error:                        # unexpected: distinguishable from a documented refusal
        return emit('error', EXIT_INTERNAL, error, *argv)
    return EXIT_OK


if __name__ == '__main__':
    sys.exit(main())
