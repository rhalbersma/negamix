# SPDX-License-Identifier: BSL-1.0
"""P1 counter-mapping audit of the matched-cost harness (design 5.2 "Audit"; gate G-WORK).

The depth-first H1 worker maps the pinned engine's `Work` counters and the native provider's counters into the work
units of design 5.2 (`matched_cost_h1.work_units`). This audit checks that mapping, unit by unit and with exact
integer equality, against counts obtained from first principles:

* an instrumented reference traversal (`Reference`) of the game written in Python (`negamix_rules`: the rules the
  ladder was trained on, independent of the C++ rules) enumerates the hidden histories per public node, the prefix
  forest cut at the horizon, each public boundary state's hidden histories and continuation forest, the information
  set rows on either side of the cut and the public decision states below each boundary state; every node is counted
  by the traversal that visits it;
* the search's logged events (rounds run; per evaluation: boundary state, how it was obtained and the iterations of a
  fresh solve; per neural candidate: whether it was accepted) fix how many traversals of which forest the
  configuration performs (`expect`). The schedule of a solve (checks at the initial budget and every `check`
  iterations below the maximum, a final evaluation unless accepted at a check) comes from the configuration, not from
  the engine's counters;
* a mapping bug cannot pass: the same run is also mapped by deliberately wrong mappings (the negative controls,
  among them the mapping of 581228b), each of which must disagree with the reference on at least one case.

Convention (documented in the evidence): one history visit is one (hidden history, public node) per traversal. A
materialized backup's forward (reach) and backward (value) sweeps are one traversal, as the procedural recursion
that does both in one visit (the counts are topology independent, checked on KP3). A typed best response is one
traversal; a candidate check or an in-solve check is two (both seats). The boundary request of a seat update is one
pass over the hidden histories of every requested boundary state. Setup (forest discovery, history-array
materialization) is excluded from the charged units and split out; the engine's `setup_histories` reports discovery
of every forest plus the prefix's materialization walk, not the continuation forests' materialization walks (the
documented setup convention; the reference reports both).

Cases (smoke inputs, seconds each; never experiments): KP3 (`kuhn`, d1, the H1 configuration: nested, adaptive rule
0, check 16, 256 iterations, tau 2e-4, native neural provider from this repository's S6 checkpoint), KP3 at tau 3e-2
(accepted and rejected candidates mix), KP3 procedural, KP13, LP3 round (`leduc`, round horizon), and S(4): the synthetic game of
the C5 caps (`c5_caps_native.py` of claude/native-envelope, read from a pinned git blob), whose public-node visit
counter is checked against a brute-force traversal of public nodes and of hidden histories.

    python matched_cost_work_audit.py [--out results/matched-cost/evidence/work-audit.json]
"""

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT/'results'/'matched-cost'/'evidence'/'work-audit.json'
SCHEMA = 'negamix.matched-cost/work-audit/1'
REQUIRED_CASES = ('kp3', 'lp3-round', 's4')
CHECKPOINTS = {'kuhn': 'results/negamix-nnue/q3/R-E/kuhn-0/checkpoint.pt.gz',
               'kuhn13': 'results/negamix-nnue/q3/E/kuhn13-0/checkpoint.pt.gz',
               'leduc': 'results/quantal-logspace/E-quantal-log-1024/leduc-0/checkpoint.pt.gz'}
H1_SEARCH = dict(iterations=256, check=16, tau=2e-4)
CASES = {
    'kp3': dict(game='kuhn', horizon='d1', topology='materialized', rows=2, rounds_per_row=2, **H1_SEARCH),
    'kp3-tau-3e-2': dict(game='kuhn', horizon='d1', topology='materialized', rows=2, rounds_per_row=2,
                         **dict(H1_SEARCH, tau=3e-2)),
    'kp3-procedural': dict(game='kuhn', horizon='d1', topology='procedural', rows=2, rounds_per_row=2, **H1_SEARCH),
    'kp13': dict(game='kuhn13', horizon='d1', topology='materialized', rows=2, rounds_per_row=2, **H1_SEARCH),
    'lp3-round': dict(game='leduc', horizon='round', topology='materialized', rows=2, rounds_per_row=2,
                      **H1_SEARCH),
}
# S(4): C5 caps (#111), claude/native-envelope a8afb99, training/c5_caps_native.py (blob pinned)
S4_SOURCE = dict(commit='a8afb99b1bcf8bd54b4dbbed89ce1ffd107511e1', path='training/c5_caps_native.py',
                 blob='ae8c11e6878f4db2a346f0575e7eee0b735266ea')
PROVENANCE_FILES = ('training/matched_cost_work_audit.py', 'training/matched_cost_h1.py',
                    'training/matched_cost_gates.py', 'training/native_provider.py', 'training/negamix_rules.py',
                    'training/kuhn_ladder.py', 'training/neural_only.py', 'training/neural_boundary.py')
CONVENTION = {
    'unit': 'one history visit = one (hidden history, public node) per traversal',
    'backup': 'a seat backup is one traversal of its forest: the materialized forward (reach) and backward (value) '
              'sweeps count once, as the procedural recursion that does both in one visit; checked: KP3 materialized '
              'and procedural charged counters are equal',
    'check': 'a typed best response is one traversal; a candidate check or an in-solve check is two (both seats)',
    'boundary': 'the boundary request of each seat update is one pass over the hidden histories of every requested '
                'public boundary state (engine boundary_histories; in the S0 driver aggregate since #108 c8163f2)',
    'commitment': 'with commitments=True (the S0 configuration, kept by H1) the pinned engine computes one typed best '
                  'response per requested state after every seat update (S5b bound); no Work field counts it; the '
                  'H1 adapter adds it as history_visits.commitment = provisional_histories / 2',
    'setup': 'excluded from charged units and split out (not_charged.setup_history_visits = engine setup_histories '
             '= discovery walks of the prefix and of every continuation forest, plus the prefix materialization walk '
             'when materialized); the continuation forests\' materialization walks are not reported by the engine: '
             'this difference is the documented setup convention, not a G-WORK disagreement',
    'not_added': 'provisional_wasted is a subset of provisional_histories; deploy_work is untouched by root-mode '
                 'stitch_accumulated',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mapping_fingerprint():
    """SHA-256 of the audited mapping's source (H1 adapter functions and component lists). G-WORK requires the
    evidence to carry the current fingerprint, so a changed mapping needs a fresh audit."""
    import matched_cost_h1 as h1
    text = '\n'.join([inspect.getsource(h1.adaptive_config), inspect.getsource(h1.work_units),
                      inspect.getsource(h1.history_visits), inspect.getsource(h1.dense_macs),
                      repr(h1.HISTORY_COMPONENTS), repr(h1.ENGINE_COUNTERS), repr(h1.NATIVE_COUNTERS)])
    return hashlib.sha256(text.encode()).hexdigest()


# --------------------------------------------------------------------------------------------- reference traversal
class Reference:
    """Independent enumeration of a game (Python rules) with an instrumented traversal: every node a traversal visits
    is counted once by it. Public nodes are the `public` tuples (actions and public chance symbols); an information
    set row is (actor, public, own private card); decision depth counts decision histories on the path."""

    def __init__(self, game, horizon):
        import negamix_rules
        self.game, self.horizon = game, horizon
        self.rules = negamix_rules.rules(game)
        if horizon.startswith('d'):
            depth = int(horizon[1:])
            self.stop = lambda s, d: d >= depth
        elif horizon == 'round' and game == 'leduc':
            self.stop = lambda s, d: s.data[0] == 1          # the first decision of the second betting round
        else:
            raise ValueError(f'no reference horizon {horizon} for {game}')
        root = [(self.rules.root, 0)]
        full = self.traverse(root, None)
        self.full = dict(histories=full['visits'], rows=len(full['rows']), public_decisions=len(full['public']))
        self.public_decisions = set(full['public'])
        prefix = self.traverse(root, self.stop)
        self.prefix = dict(histories=prefix['visits'], rows=[sum(r[0] == s for r in prefix['rows']) for s in (0, 1)])
        groups = {}
        for state, d in prefix['leaves']:
            groups.setdefault(state.public, []).append((state, d))
        self.boundary = {}
        for public, leaves in groups.items():
            cont = self.traverse(leaves, None)
            base = leaves[0][1]
            levels = {d - base for _, d in cont['decisions']}
            self.boundary[public] = dict(
                histories=len(leaves), continuation=cont['visits'],
                rows=[sum(r[0] == s for r in cont['rows']) for s in (0, 1)],
                subtree=len(cont['public']), levels=len(levels))

    def traverse(self, roots, stop):
        """One traversal from `roots` [(state, decision depth)], stopping after visiting a decision history where
        stop(state, depth) holds. Returns its visit count, the stopped leaves, the rows and public decision nodes
        it passed (stopped leaves excluded) and its decision histories."""
        visits, leaves, rows, public, decisions = 0, [], set(), set(), []
        stack = list(reversed(roots))
        while stack:
            state, d = stack.pop()
            visits += 1
            if state.actor >= 0:
                if stop is not None and stop(state, d):
                    leaves.append((state, d))
                    continue
                rows.add((state.actor, state.public, state.cards[state.actor]))
                public.add(state.public)
                decisions.append((state, d))
            children = [c for _, c in self.rules.edges(state)]
            stack.extend((c, d + (state.actor >= 0)) for c in reversed(children))
        return dict(visits=visits, leaves=leaves, rows=rows, public=public, decisions=decisions)

    def sums(self):
        b = self.boundary.values()
        return dict(states=len(self.boundary), histories=sum(x['histories'] for x in b),
                    continuation=sum(x['continuation'] for x in b), subtree=sum(x['subtree'] for x in b),
                    levels=max((x['levels'] for x in b), default=0))

    def setup(self, topology):
        """Setup traversals: discovery of the prefix and continuation forests, and (materialized) the walks that
        build their history arrays. Returns (all setup visits, the engine's reporting convention)."""
        s = self.sums()
        discovery = self.prefix['histories'] + s['continuation']
        materialized = topology == 'materialized'
        full = discovery + (self.prefix['histories'] + s['continuation'] if materialized else 0)
        reported = discovery + (self.prefix['histories'] if materialized else 0)
        return full, reported

    def expect(self, conf, rounds, evals, candidates):
        """Expected engine counters, native provider counters and 5.2 units of `rounds` outer rounds with the logged
        events: evals [(round, public, kind, iterations)] and candidates [(round, public, accepted)]."""
        problems = []
        updates = 2*rounds
        s = self.sums()
        first, step, top = min(conf['check'], conf['iterations']), conf['check'], conf['iterations']
        if len(evals) != updates*s['states']:
            problems.append(f'{len(evals)} evaluations logged, {updates*s["states"]} expected (every state per update)')
        if Counter((r, p) for r, p, _, _ in evals) != Counter({(r, p): 2 for r in {e[0] for e in evals}
                                                                for p in self.boundary}):
            problems.append('evaluations are not one per boundary state and seat update')
        accepted_neural = Counter((r, p) for r, p, a in candidates if a)
        accepted_eval = Counter((r, p) for r, p, k, _ in evals if k == 7)
        if accepted_neural != accepted_eval:
            problems.append('accepted candidates differ between the neural log and the evaluation log')
        provisional = wasted = commitment = nested = nested_rows = solves = iterations = checks = early = 0
        for _, public, kind, it in evals:
            b = self.boundary[public]
            provisional += 2*b['continuation']           # the candidate check: both seats' typed best responses
            commitment += b['continuation']              # S5b bound after the update: one typed best response
            if kind == 7:
                if it != 0:
                    problems.append(f'accepted candidate with {it} iterations')
                continue
            if kind not in (1, 2, 3, 5):
                problems.append(f'evaluation kind {kind} cannot occur in this configuration')
                continue
            wasted += 2*b['continuation']
            accepted = kind == 1
            if accepted and not (first <= it < top and (it - first) % step == 0):
                problems.append(f'early acceptance at iteration {it} is off the check schedule')
            if not accepted and it != top:
                problems.append(f'unaccepted solve stopped at {it}, not {top}')
            n_checks = len(range(first, min(it, top - 1) + 1, step))
            passes = 2*it + 2*n_checks + (0 if accepted else 2)
            nested += passes*b['continuation']
            nested_rows += it*sum(b['rows'])
            solves += 1
            iterations += it
            checks += n_checks
            early += accepted
        n_accepted = sum(1 for e in evals if e[2] == 7)
        engine = dict(histories=updates*self.prefix['histories'], continuation_histories=0,
                      rows_updated=rounds*sum(self.prefix['rows']), seat_updates=updates, boundary_calls=updates,
                      boundary_requests=updates*s['states'], boundary_histories=updates*s['histories'],
                      cache_hits=0, provisional_evaluations=len(evals), provisional_histories=provisional,
                      provisional_wasted=wasted, provisional_accepted=0, nested_solves=solves,
                      nested_iterations=iterations, nested_histories=nested, nested_rows_updated=nested_rows,
                      adaptive_checks=checks, early_accepted=early, neural_calls=updates,
                      neural_queries=updates*s['states'], neural_candidates=len(candidates),
                      neural_accepted=n_accepted, tremble_checks=0)
        native = dict(calls=updates, queries=updates*s['states'], forwards=updates*s['levels'],
                      states_evaluated=updates*s['subtree'])
        hist = dict(optimization=updates*self.prefix['histories'], boundary=updates*s['histories'],
                    certification_evaluation=provisional, correction=nested, commitment=commitment)
        units = dict(hist, network_evaluations=native['states_evaluated'],
                     rows_updated=engine['rows_updated'] + nested_rows, public_expansions=updates*s['states'],
                     interventions=solves, accepted=n_accepted,
                     history_visits=dict(total=sum(hist.values()), **hist))
        return dict(engine=engine, native=native, units=units, problems=problems)


# --------------------------------------------------------------------------------------------- mappings under test
def h1_mapping(before, after, nat_before, nat_after):
    """The H1 worker's mapping (the code under audit)."""
    import matched_cost_h1 as h1
    work, _, _ = h1.work_units(before, after, nat_before, nat_after)
    return dict(work, history_visits=h1.history_visits(work))


def _control(change):
    def mapping(before, after, nat_before, nat_after):
        import matched_cost_h1 as h1
        work, _, n = h1.work_units(before, after, nat_before, nat_after)
        change(work, {k: int(after[k] - before[k]) for k in after if isinstance(after[k], int)}, n, after)
        return dict(work, history_visits=dict(total=sum(work[k] for k in h1.HISTORY_COMPONENTS),
                                              **{k: work[k] for k in h1.HISTORY_COMPONENTS}))
    return mapping


def _pre_audit(w, d, n, after):            # the H1 mapping at 581228b: no boundary request, no commitment pass
    w['boundary'] = w['commitment'] = 0


def _wasted_twice(w, d, n, after):         # wasted candidate checks added on top of the checks that contain them
    w['certification_evaluation'] += d['provisional_wasted']


def _setup_charged(w, d, n, after):        # setup visits charged to the call
    w['optimization'] += int(after['setup_histories'])


def _prefix_rows_only(w, d, n, after):     # nested row updates omitted
    w['rows_updated'] = d['rows_updated']


def _network_calls(w, d, n, after):        # provider calls instead of public-state forwards
    w['network_evaluations'] = n['calls']


def _expansions_twice(w, d, n, after):     # boundary requests counted per seat in both seat updates' totals
    w['public_expansions'] = 2*d['boundary_requests']


CONTROLS = {'pre-audit-581228b': _control(_pre_audit), 'wasted-checks-twice': _control(_wasted_twice),
            'setup-charged': _control(_setup_charged), 'prefix-rows-only': _control(_prefix_rows_only),
            'network-calls': _control(_network_calls), 'expansions-twice': _control(_expansions_twice)}


def compare(expected, got, prefix=''):
    """Exact comparison of nested integer dicts; returns the mismatches [(key, expected, got)]."""
    out = []
    for k, v in expected.items():
        if isinstance(v, dict):
            out += compare(v, got.get(k, {}) if isinstance(got, dict) else {}, f'{prefix}{k}.')
        elif k not in got or got[k] != v or type(got[k]) is not int:
            out.append((f'{prefix}{k}', v, got.get(k)))
    return out


# --------------------------------------------------------------------------------------------- native cases
def run_case(name, conf, module=None):
    """One native case: the H1 search configuration on a repository checkpoint, `rows` rows of `rounds_per_row`
    rounds each, every row checked against the reference. Returns (evidence, snapshots) where snapshots let other
    mappings (the negative controls) be evaluated on the same run."""
    import numpy as np
    import torch
    import matched_cost_h1 as h1
    import native_provider
    from neural_boundary import FrozenNetwork
    torch.set_num_threads(1)
    ns = module or native_provider.load_module()
    game, horizon = conf['game'], conf['horizon']
    ref = Reference(game, horizon)
    info = ns.game_info(game)
    paths = [tuple(int(x) for x in p) for p in info['paths']]
    public_of = dict(enumerate(paths))
    problems = []
    structure = dict(python_histories=ref.full['histories'], engine_histories=int(info['histories']),
                     python_rows=ref.full['rows'], engine_rows=len(info['counts']),
                     python_public_decisions=ref.full['public_decisions'], engine_observations=int(info['observations']))
    if (ref.full['histories'], ref.full['rows'], ref.full['public_decisions']) != (
            structure['engine_histories'], structure['engine_rows'], structure['engine_observations']) \
            or set(paths) != ref.public_decisions:
        problems.append('the Python rules and the engine game differ (histories, rows or public decision nodes)')
    path = ROOT/CHECKPOINTS[game]
    frozen = FrozenNetwork(path)
    net = native_provider.from_frozen(frozen, ns)
    weights = {k: v.numpy() for k, v in frozen.net.state_dict().items()}
    macs_torch = sum(getattr(frozen.net, k).in_features*getattr(frozen.net, k).out_features
                     for k in ('shared', 'strategic', 'value', 'policy'))
    macs = dict(h1_dense_macs=h1.dense_macs(weights), torch_linear_macs=int(macs_torch),
                note='the native forward applies shared, strategic, value and policy once per public state')
    if macs['h1_dense_macs'] != macs['torch_linear_macs']:
        problems.append('dense MACs per forward differ')
    search = ns.Search(game, conf['topology'], horizon, 'nested', nested_iterations=conf['iterations'],
                       adaptive=h1.adaptive_config(conf))
    search.set_native_neural(net)
    net.reset_counters()
    constructed = search.work()
    sinfo = search.info()
    engine_boundary = {public_of[int(b['observation'])]: int(b['histories']) for b in sinfo['boundary']}
    ref_boundary = {p: b['histories'] for p, b in ref.boundary.items()}
    structure['boundary'] = {'.'.join(map(str, p)) or 'root': dict(ref.boundary[p], engine_histories=engine_boundary.get(p))
                             for p in sorted(ref.boundary)}
    structure['prefix'] = dict(ref.prefix, engine_rows=int(sinfo['rows']), engine_leaves=int(sinfo['leaves']))
    if engine_boundary != ref_boundary or int(sinfo['rows']) != sum(ref.prefix['rows']) \
            or int(sinfo['leaves']) != sum(ref_boundary.values()):
        problems.append('the engine forest differs from the reference forest (boundary states, histories or rows)')
    full_setup, reported_setup = ref.setup(conf['topology'])
    setup = dict(engine_at_construction=int(constructed['setup_histories']), reference_engine_convention=reported_setup,
                 reference_all_setup_traversals=full_setup,
                 unreported_by_convention=full_setup - reported_setup,
                 charged_at_construction={k: v for k, v in constructed.items()
                                          if k != 'setup_histories' and v != 0})
    if setup['engine_at_construction'] != reported_setup:
        problems.append('engine setup_histories differs from the documented setup convention')
    if setup['charged_at_construction']:
        problems.append('charged counters are nonzero after construction')
    accumulators = int(net.accumulator_updates)
    rows, snapshots = [], []
    before, nat_before, done = constructed, net.counters(), 0
    for row in range(conf['rows']):
        search.advance(conf['rounds_per_row'])
        search.stitch_accumulated()                  # the worker stitches every row (no history traversal)
        after, nat_after = search.work(), net.counters()
        r0, r1 = done, done + conf['rounds_per_row']
        done = r1
        log, nlog = search.evaluation_log(), search.neural_log()
        evals = [(int(r), public_of[int(o)], int(k), int(i))
                 for r, o, k, i in zip(log['round'], log['observation'], log['kind'], log['iterations']) if r0 < r <= r1]
        cands = [(int(r), public_of[int(o)], bool(a))
                 for r, o, a in zip(nlog['round'], nlog['observation'], nlog['accepted']) if r0 < r <= r1]
        exp = ref.expect(conf, conf['rounds_per_row'], evals, cands)
        engine_delta = {k: int(after[k] - before[k]) for k in exp['engine']}
        native_delta = {k: int(nat_after[k] - nat_before[k]) for k in exp['native']}
        mapped = h1_mapping(before, after, nat_before, nat_after)
        mism = dict(engine=compare(exp['engine'], engine_delta), native=compare(exp['native'], native_delta),
                    units=compare(exp['units'], mapped))
        if int(after['setup_histories']) != setup['engine_at_construction']:
            mism['setup'] = [('setup_histories', setup['engine_at_construction'], int(after['setup_histories']))]
        kinds = Counter(k for _, _, k, _ in evals)
        rows.append(dict(rounds=[r0 + 1, r1], events=dict(evaluations=len(evals), kinds={str(k): v for k, v in sorted(kinds.items())},
                                                          candidates=len(cands), accepted=sum(a for *_, a in cands)),
                         expected=exp, engine=engine_delta, native=native_delta, mapped=mapped,
                         mismatches={k: v for k, v in mism.items() if v}, status='pass' if not exp['problems']
                         and not any(mism.values()) else 'fail'))
        snapshots.append((before, after, nat_before, nat_after, exp['units']))
        before, nat_before = after, nat_after
    # commitment passes: the engine counts them nowhere; their number is witnessed by the commitment weights, which
    # gain one fade step and +1 per pass: w_t = ((t - 1)/t)^5 w_{t-1} + 1 for each (state, seat) and outer round t
    total_rounds = conf['rows']*conf['rounds_per_row']
    w = 0.
    for t in range(1, total_rounds + 1):
        w = ((t - 1)/t)**5*w + 1.
    weights = [float(c[f'weight{s}']) for c in search.commitments() for s in (0, 1)]
    commitments = dict(states=len(search.commitments()), expected_weight=w, max_abs_deviation=max(abs(x - w) for x in weights),
                       passes_per_state_and_seat=total_rounds, witness='S5b weight recursion (float; not a counter)')
    if not commitments['max_abs_deviation'] <= 1e-12*w or commitments['states'] != len(ref.boundary):
        problems.append('commitment weights do not witness one commitment pass per state and seat update')
    accumulator = dict(at_construction=accumulators, after_search=int(net.accumulator_updates),
                       note='accumulators are built once at construction (setup); no row updates during search')
    if accumulator['after_search'] != accumulator['at_construction']:
        problems.append('accumulator rows changed during search')
    status = 'pass' if not problems and all(r['status'] == 'pass' for r in rows) else 'fail'
    evidence = dict(status=status, config=conf, checkpoint=dict(path=CHECKPOINTS[game], sha256=sha256(path)),
                    structure=structure, setup=setup, commitments=commitments, dense_macs=macs,
                    accumulator_rows=accumulator, rows=rows, problems=problems)
    return evidence, snapshots


def controls(snapshots):
    """Each negative-control mapping on every case's snapshots: number of rows where it disagrees."""
    out = {}
    for name, mapping in CONTROLS.items():
        out[name] = {}
        for case, snaps in snapshots.items():
            bad = 0
            for before, after, nat_before, nat_after, units in snaps:
                bad += bool(compare(units, mapping(before, after, nat_before, nat_after)))
            out[name][case] = bad
    return {name: dict(rows_disagreeing=v, detected=any(v.values())) for name, v in out.items()}


# --------------------------------------------------------------------------------------------- S(4)
def load_s4(source=S4_SOURCE):
    """The C5 caps module at its pinned blob, as a module object (never imported from a working tree)."""
    spec = f"{source['commit']}:{source['path']}"
    blob = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', spec], capture_output=True, text=True, check=True).stdout.strip()
    if blob != source['blob']:
        raise ValueError(f'{spec} is blob {blob}, pinned {source["blob"]}')
    text = subprocess.run(['git', '-C', str(ROOT), 'cat-file', 'blob', blob], capture_output=True, text=True,
                          check=True).stdout
    mod = types.ModuleType('c5_caps_native_pinned')
    mod.__file__ = spec
    exec(compile(text, spec, 'exec'), mod.__dict__)
    return mod


def s4_reference(L, prior, root=(), stop=None):
    """Brute-force traversal of S(k) from public node `root`: every public node to length L, stopping (after the
    visit) where stop(node) holds. Returns (public-node visits, hidden-history visits): each public node holds one
    hidden history per solver type with positive prior, all of which a traversal touches."""
    public = histories = 0
    stack = [root]
    while stack:
        p = stack.pop()
        public += 1
        histories += sum(1 for c in prior if c > 0)
        if len(p) == L or (stop is not None and p != root and stop(p)):
            continue
        stack.extend((p + (1,), p + (0,)))
    return public, histories


def run_s4():
    import numpy as np
    problems = []
    try:
        mod = load_s4()
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        return dict(status='fail', problems=[f'S(4) source unavailable: {exc}'], source=S4_SOURCE)
    game = mod.SGame(4, 7)
    L, prior = game.L, game.c
    checks = {}
    # full exploiter best response at the root
    ref_full = s4_reference(L, prior)
    checks['full_best_response'] = dict(c5=int(mod.best_response(game, game.sig)[1]), reference_public=ref_full[0],
                                        reference_histories=ref_full[1])
    # F3 certification: R3 regions (length 6), then R2 (length 4) with the R3 caps as leaves; 3 passes per root with
    # the certification point (types e_0, e_1 and w0), 2 without
    for with_w0, passes in ((True, 3), (False, 2)):
        r3 = sum(passes*s4_reference(L, prior, p)[0] for p in mod.pubs(6))
        r2 = sum(passes*s4_reference(L, prior, p, stop=lambda q: len(q) == 6)[0] for p in mod.pubs(4))
        h3 = sum(passes*s4_reference(L, prior, p)[1] for p in mod.pubs(6))
        h2 = sum(passes*s4_reference(L, prior, p, stop=lambda q: len(q) == 6)[1] for p in mod.pubs(4))
        checks[f'certification_{"envelope" if with_w0 else "per_type"}'] = dict(
            c5=int(mod.f3_certify(game, with_w0).visits), reference_public=r3 + r2, reference_histories=h3 + h2)
    # one cap decision at R1 = (0, 1) (F3): the region down to the certified length-4 caps, then one stored sibling
    # value per ancestor (their reaches are unchanged by a change at R1)
    R1 = (0, 1)
    caps = mod.f3_certify(game, True)
    keep = mod.NestedCaps(game)
    keep.caps = {p: c for p, c in caps.caps.items() if len(p) == 4 and p[:2] == R1}
    v_old, _, stored = mod.best_response(game, game.sig)
    sig2 = dict(game.sig)
    sig2[R1] = .5*game.sig[R1] + .5*np.array([.2, .7])
    _, visits, recomputed = mod.decide(game, sig2, game.sig, R1, keep, stored, v_old, .002)
    region = s4_reference(L, prior, R1, stop=lambda q: len(q) == 4)
    checks['cap_decision'] = dict(c5=int(visits), reference_public=region[0] + len(R1),
                                  reference_histories=region[1], stored_sibling_reads=len(R1),
                                  recomputed=int(recomputed))
    for k, c in checks.items():
        if c['c5'] != c['reference_public']:
            problems.append(f'{k}: C5 counted {c["c5"]} public-node visits, the brute-force traversal {c["reference_public"]}')
    types_ = int(sum(1 for c in prior if c > 0))
    for k in ('full_best_response', 'certification_envelope', 'certification_per_type'):
        if checks[k]['reference_histories'] != types_*checks[k]['reference_public']:
            problems.append(f'{k}: history visits are not {types_} per public-node visit')
    return dict(status='pass' if not problems else 'fail', source=S4_SOURCE,
                game=dict(streets=game.k, public_length=L, solver_types=types_, prior=[float(x) for x in prior],
                          seed=7),
                unit=('C5 counts public-node visits of type-vectorized passes; in design 5.2 history units a traversal '
                      f'visit is {types_} history visits (one per solver type); a stored sibling value read during a '
                      'cap decision is a scalar lookup, not a traversal (2 of the 9 decision visits on S(4)). The '
                      'depth-first engine does not run S(k): this case audits the H3 counter source (P8 adapter).'),
                checks=checks, problems=problems)


# --------------------------------------------------------------------------------------------- provenance and run
def provenance(module):
    def git(*args):
        try:
            return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True,
                                  check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return 'unknown'
    from native_s0_driver import ENGINE_REF
    files = {p: sha256(ROOT/p) for p in PROVENANCE_FILES}
    return dict(commit=git('rev-parse', 'HEAD').strip(),
                dirty=sorted(x[3:] for x in git('status', '--porcelain').splitlines() if x.strip()),
                files=files, mapping_fingerprint=mapping_fingerprint(),
                core=dict(cpp_tree=git('rev-parse', 'HEAD:cpp').strip(),
                          pinned_cpp_tree=git('rev-parse', f'{ENGINE_REF}:cpp').strip(), engine_ref=ENGINE_REF),
                extension=dict(tree=git('rev-parse', 'HEAD:cpp-ext').strip(), version=getattr(module, 'extension_version', None),
                               binary=str(Path(module.__file__).relative_to(ROOT)), binary_sha256=sha256(module.__file__)),
                host=dict(threads={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')},
                          nice=os.nice(0)))


def audit(cases=CASES, s4=True):
    import native_provider
    module = native_provider.load_module()
    out, snapshots = {}, {}
    for name, conf in cases.items():
        out[name], snapshots[name] = run_case(name, conf, module)
    ctl = controls(snapshots)
    if s4:
        out['s4'] = run_s4()
    missing = [c for c in REQUIRED_CASES if c not in out]
    status = 'pass' if (not missing and all(c['status'] == 'pass' for c in out.values())
                        and all(c['detected'] for c in ctl.values())) else 'fail'
    return dict(schema=SCHEMA, gate='G-WORK', status=status, required_cases=list(REQUIRED_CASES), missing=missing,
                convention=CONVENTION, mapping='matched_cost_h1.work_units + history_visits (H1 worker)',
                cases=out, negative_controls=ctl, provenance=provenance(module))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', default=str(EVIDENCE))
    args = p.parse_args(argv)
    report = audit()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + '.tmp')
    tmp.write_text(json.dumps(report, indent=1, sort_keys=True, default=list) + '\n')
    tmp.replace(out)
    summary = {k: v['status'] for k, v in report['cases'].items()}
    print(json.dumps(dict(status=report['status'], cases=summary,
                          controls={k: v['detected'] for k, v in report['negative_controls'].items()}), sort_keys=True))
    return 0 if report['status'] == 'pass' else 1


if __name__ == '__main__':
    sys.exit(main())
