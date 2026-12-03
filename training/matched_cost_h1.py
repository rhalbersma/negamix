# SPDX-License-Identifier: BSL-1.0
"""H1 runner of the matched-cost harness: network capacity under one native depth-first search (design 1, 9, 5.6).

INACTIVE until its gates pass (design 8): `run` evaluates the controller's certification evidence first and refuses
(native_s0_driver.Refusal, exit code 3, mapped to Blocked) before anything is loaded, then pins, parity and the
other gates. `--smoke` exercises the code path on tiny inputs: its records are `smoke: true, certifiable: false`,
never written under results/, and are not experiments.

    python matched_cost_h1.py PLAN OUT_DIR [--smoke]

PLAN (JSON): schema "negamix.matched-cost/plan/1", hypothesis "H1", game (kuhn | kuhn13), controller (a read-only
calibration-controller checkout, or null), s8_revision, extension_revision, extension_tree, decision_budget
{version: 1, move_budget_ns} (the #105 contract; absent = smoke-test override), seeds, search {horizon, iterations,
check, tau, rounds_per_row, rows}, networks [{id, status: certified | exploratory, width: [acc, hidden],
seeds: {seed: source}}] with source as in matched_cost_ladder (resume-zip | capacity-pack | checkpoint).

Every (network, seed) trajectory runs in its own subprocess under the counting allocator (when built), so absolute
live memory belongs to that arm alone. One record per trajectory row: the deployed profile after that row is paired
with the cumulative (L3) cost of the lifetime that produced it; the L1 maximum is the per-decision cost the budget
bounds.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import matched_cost_gates as gates_mod
import native_s0_driver as driver
from matched_cost_lifecycle import Call, Profile, Sequence
from matched_cost_memory import MemoryMeter, build_counter, counter_environment
from matched_cost_schema import write_record

ROOT = Path(__file__).resolve().parent.parent
PLAN_SCHEMA = 'negamix.matched-cost/plan/1'
PLAN_KEYS = {'schema', 'hypothesis', 'game', 'controller', 's8_revision', 'extension_revision', 'extension_tree',
             'seeds', 'search', 'networks'}
GAMES = {'kuhn': ('milli-native', 1e-3), 'kuhn13': ('milli-native', 1e-3)}
RECORD_GAME = {'kuhn': 'kp3', 'kuhn13': 'kp13'}       # schema (controller) names
HARNESS = ('training/matched_cost_h1.py', 'training/matched_cost_gates.py', 'training/matched_cost_ladder.py',
           'training/matched_cost_lifecycle.py', 'training/matched_cost_memory.py', 'training/matched_cost_schema.py',
           'training/matched_cost_decompose.py', 'training/matched_cost_work_audit.py', 'training/native_provider.py',
           'training/matched_cost_h1_analysis.py')


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    missing = PLAN_KEYS - set(plan)
    if missing or plan.get('schema') != PLAN_SCHEMA or plan.get('hypothesis') != 'H1':
        raise driver.Refusal(f'not an H1 plan (missing {sorted(missing)})')
    if plan['game'] not in GAMES:
        raise driver.Refusal(f"H1 infrastructure covers KP3 and KP13 only, not {plan['game']}")
    b = plan.get('decision_budget')
    if b is not None and (b.get('version') != 1 or not float(b.get('move_budget_ns', 0)) > 0):
        raise driver.Refusal('decision_budget must be {"version": 1, "move_budget_ns": > 0}')
    return plan


def budget_of(plan):
    b = plan.get('decision_budget')
    if b is None:
        return dict(decision_budget=None, source='smoke_override', certifiable=False, kind='trajectory-row',
                    value=0, schedule_source='none (smoke)')
    return dict(decision_budget=dict(version=1, move_budget_ns=float(b['move_budget_ns'])), source='plan',
                certifiable=True, kind='trajectory-row', value=0, schedule_source=plan.get('schedule_source', 'plan'))


def harness_provenance():
    files = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in HARNESS}
    try:
        head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = 'unknown'
    return dict(commit=head, files=files)


CERTIFIED_ARCHIVE = 'results/calibration/report/primary/{game}-resume.zip'
LADDER_PACK = 'results/nnue-capacity/checkpoints/{game}-negamix-equal-{acc}-{hidden}-{seed}-E-f{fit:06d}.zip'
LADDER_MEMBER = '{game}/negamix-equal/{acc}-{hidden}/{seed}/E/{fit:06d}.pt.gz'


def kp_plan(controller, game, extension_revision, extension_tree, search, decision_budget=None,
            ladder=((256, 64, 64),), seeds=(0, 42)):
    """An H1 plan for KP3/KP13: the controller's certified E lane (from its matrix: widths and artifact SHA-256s,
    read from the resume archive) against #104 width-ladder E packs (exploratory, archive SHA-256 pinned)."""
    from matched_cost_ladder import sha256_file
    matrix = gates_mod.load_matrix(controller)
    e = matrix['games'][game]['E']
    width = list(e['identity']['config']['width'])
    networks = [dict(id=f'{width[0]}-{width[1]}-certified', status='certified', width=width,
                     seeds={str(s): dict(kind='resume-zip', archive=CERTIFIED_ARCHIVE.format(game=game),
                                         member=e['seeds'][str(s)]['artifact']['path'],
                                         sha256=e['seeds'][str(s)]['artifact']['sha256']) for s in seeds})]
    for acc, hidden, fit in ladder:
        srcs = {}
        for s in seeds:
            archive = LADDER_PACK.format(game=game, acc=acc, hidden=hidden, seed=s, fit=fit)
            srcs[str(s)] = dict(kind='capacity-pack', archive=archive, archive_sha256=sha256_file(Path(controller)/archive),
                                member=LADDER_MEMBER.format(game=game, acc=acc, hidden=hidden, seed=s, fit=fit))
        networks.append(dict(id=f'{acc}-{hidden}-ladder', status='exploratory', width=[acc, hidden], seeds=srcs))
    plan = dict(schema=PLAN_SCHEMA, hypothesis='H1', game=game, controller=str(controller),
                s8_revision=driver.ENGINE_REF, extension_revision=extension_revision, extension_tree=extension_tree,
                seeds=list(seeds), search=search, networks=networks)
    if decision_budget is not None:
        plan['decision_budget'] = dict(version=1, move_budget_ns=float(decision_budget))
    return plan


# --------------------------------------------------------------------------------------------- gate matrix
def gate_matrix(plan_path, scratch=None):
    """Every H1 gate evaluated individually, without refusing at the first failure (design 8): the report that must
    precede any substantive run. Loading steps that cannot run because an earlier input is missing are reported as
    failures with their precise reason. Nothing is run beyond export and parity checks."""
    plan = load_plan(plan_path)
    game, controller = plan['game'], plan.get('controller')
    matrix = gates_mod.load_matrix(controller) if controller else None
    gates = {'G-S0': gates_mod.g_s0(matrix, game), 'G-NET': gates_mod.g_net(matrix, game, plan['networks'])}
    import native_provider
    module = native_provider.load_module()
    gates['G-PIN'] = gates_mod.g_pin(plan)
    gates['G-NATIVE'] = gates_mod.g_native(module)
    gates['G-WORK'] = gates_mod.g_work()
    scratch = Path(scratch or tempfile.mkdtemp(prefix='matched-cost-gates-'))
    prepared, errors = [], {}
    if controller is None:
        errors['controller'] = 'no controller checkout in the plan'
    else:
        from matched_cost_ladder import prepare
        for n in plan['networks']:
            for seed in plan['seeds']:
                try:
                    prepared.append(prepare(n['id'], seed, n['seeds'][str(seed)], game, controller, scratch, module))
                except (driver.Refusal, OSError, KeyError, ValueError) as exc:
                    errors[f"{n['id']}/{seed}"] = f'{type(exc).__name__}: {exc}'
    if errors or not prepared:
        for g in ('G-LADDER', 'G-INF', 'G-SCORE'):
            gates[g] = gates_mod.gate('fail', reason='network preparation failed', errors=errors)
    else:
        gates['G-LADDER'] = gates_mod.g_ladder(prepared)
        gates['G-INF'] = gates_mod.g_inf(prepared)
        gates['G-SCORE'] = gates_mod.g_score(prepared)
    gates['G-TIME'] = gates_mod.g_time()
    status = {g: gates.get(g, gates_mod.gate('fail', reason='not evaluated'))['status']
              for g in gates_mod.REQUIRED['H1']}
    return dict(schema='negamix.matched-cost/gates/1', game=game, plan=plan, gates=gates, status=status,
                all_pass=all(v in ('pass', 'not-applicable') for v in status.values()),
                networks={f"{p['id']}/{p['seed']}": dict(provenance=p['provenance'], parity=p['parity'],
                                                          exploit_units_max_abs=p['exploit_units_max_abs'],
                                                          parameters=p['parameters'],
                                                          meta={k: p['meta'][k] for k in ('accumulator', 'width')
                                                                if k in p['meta']})
                          for p in prepared},
                harness=harness_provenance())


# --------------------------------------------------------------------------------------------- parent process
def run(plan_path, out_dir, smoke=False, scratch=None, counter=None, repeats=1):
    plan = load_plan(plan_path)
    game, controller = plan['game'], plan.get('controller')
    matrix = gates_mod.load_matrix(controller) if controller else None
    gates = {'G-S0': gates_mod.g_s0(matrix, game), 'G-NET': gates_mod.g_net(matrix, game, plan['networks'])}
    if not smoke:
        gates_mod.require(gates, 'H1', gates_mod.EARLY)           # refuse before anything is loaded
    import native_provider
    module = native_provider.load_module()
    gates['G-PIN'] = gates_mod.g_pin(plan) if not smoke else gates_mod.gate('fail', reason='not evaluated in smoke')
    gates['G-NATIVE'] = gates_mod.g_native(module)
    gates['G-WORK'] = gates_mod.g_work()
    if not smoke:
        gates_mod.require(gates, 'H1', ('G-PIN', 'G-NATIVE', 'G-WORK'))
    scratch = Path(scratch or tempfile.mkdtemp(prefix='matched-cost-'))
    prepared, specs = [], []
    for n in plan['networks']:
        for seed in plan['seeds']:
            source = n['seeds'][str(seed)]
            if controller is not None:
                from matched_cost_ladder import prepare
                p = prepare(n['id'], seed, source, game, controller, scratch, module)
                prepared.append(p)
                specs.append(dict(network=n, seed=seed, export=p['export'], frozen=None, provenance=p['provenance']))
            elif smoke and source['kind'] == 'checkpoint':
                from matched_cost_ladder import materialize
                path, provenance = materialize(source, None, scratch)
                specs.append(dict(network=n, seed=seed, export=None, frozen=str(path), provenance=provenance))
            else:
                raise driver.Refusal('a controller checkout is required outside smoke mode')
    if prepared:
        gates['G-LADDER'] = gates_mod.g_ladder(prepared)
        gates['G-INF'] = gates_mod.g_inf(prepared)
        gates['G-SCORE'] = gates_mod.g_score(prepared)
    else:
        for g in ('G-LADDER', 'G-INF', 'G-SCORE'):
            gates[g] = gates_mod.gate('fail', reason='no controller export (smoke)')
    if not smoke:
        gates_mod.require(gates, 'H1', tuple(g for g in gates_mod.REQUIRED['H1'] if g != 'G-TIME'))
    if counter is None:
        try:
            counter = build_counter(scratch/'alloc_counter.so')
        except (RuntimeError, subprocess.CalledProcessError):
            counter = None
    env = counter_environment(counter) if counter else dict(os.environ)
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('OMP_NUM_THREADS', '1')
    written = []
    for rep, order in enumerate(interleaving(specs, repeats)):
        for k, spec in enumerate(order):
            spec = dict(spec, plan=plan, gates=gates, smoke=smoke, interleave_position=k, repeat=rep,
                        pins=dict(core=gates['G-PIN']['evidence'].get('core'),
                                  extension=gates['G-PIN']['evidence'].get('extension')))
            tag = f"{spec['network']['id']}-{spec['seed']}" + (f'-r{rep}' if repeats > 1 else '')
            spec_path = scratch/f'spec-{tag}.json'
            spec_path.write_text(json.dumps(spec, default=str))
            rows_path = scratch/f'rows-{tag}.json'
            subprocess.run([sys.executable, str(Path(__file__)), '--worker', str(spec_path), str(rows_path)],
                           check=True, env=env, cwd=str(ROOT/'training'))
            for r, record in enumerate(json.loads(rows_path.read_text())):
                written.append(write_record(Path(out_dir)/f'h1-{game}-{tag}-{r + 1:04d}.json', record))
    return written


def interleaving(specs, repeats):
    """Design 9: interleaved repeats in ABBA order across arms. Per repeat, the (network, seed) trajectories of each
    seed run consecutively with the network order reversed on odd repeats."""
    seeds = list(dict.fromkeys(s['seed'] for s in specs))
    out = []
    for rep in range(repeats):
        order = []
        for seed in seeds:
            arms = [s for s in specs if s['seed'] == seed]
            order += arms if rep % 2 == 0 else arms[::-1]
        out.append(order)
    return out


# --------------------------------------------------------------------------------------------- work mapping
# The counter adapter of design 5.2 (P1), audited by matched_cost_work_audit (G-WORK): engine `Work` deltas and native
# provider counters of one call -> the call's work in 5.2 units. One history visit is one (hidden history, public node)
# per traversal; components:
#   optimization              prefix backups of the outer seat updates (`histories`; `continuation_histories` is a
#                             fixed-profile boundary's, zero with the nested boundary)
#   boundary                  the boundary request of every seat update: one visit per hidden history of each
#                             requested public boundary state (`boundary_histories`; the S0 driver counts it since
#                             #108 c8163f2)
#   certification_evaluation  exact checks of the reconstructed candidates (`provisional_histories`: both seats'
#                             typed best responses over the continuation forest)
#   correction                corrective nested solves after rejected candidates, with their in-solve checks
#                             (`nested_histories`)
#   commitment                the S5b commitment bound the pinned engine computes after every seat update for every
#                             requested state (`commitments=True`, as the S0 configuration): one typed best response
#                             over the continuation forest. The engine counts it in no Work field; with exactly one
#                             candidate check (two such passes) per request it is provisional_histories / 2.
# Not charged: setup (forest discovery and materialization, `setup_histories`, reported under not_charged).
# `provisional_wasted` is a subset of `provisional_histories` and is never added.
HISTORY_COMPONENTS = ('optimization', 'boundary', 'certification_evaluation', 'correction', 'commitment')
ENGINE_COUNTERS = ('histories', 'continuation_histories', 'boundary_histories', 'provisional_histories',
                   'provisional_evaluations', 'nested_histories', 'rows_updated', 'nested_rows_updated',
                   'boundary_requests', 'neural_candidates', 'neural_accepted')
NATIVE_COUNTERS = ('total_ns', 'inference_ns', 'states_evaluated', 'calls')


def adaptive_config(conf):
    """The H1 search configuration: the S0 driver's (fixed S4 rule 0, native neural candidate first, forget)."""
    return dict(rule=0, low=conf['check'], check=conf['check'], tolerance=conf['tau'], commitments=True, neural=True,
                forget=True)


def work_units(before, after, nat_before, nat_after):
    """(work, wall shares, native deltas) of one call from engine Work dicts and native provider counters taken
    before and after it. Refuses (InvalidReport) when the call does not have the H1 structure the mapping relies on:
    one candidate check per boundary request and no other provisional evaluation."""
    d = {k: int(after[k] - before[k]) for k in ENGINE_COUNTERS}
    n = {k: int(nat_after[k] - nat_before[k]) for k in NATIVE_COUNTERS}
    requests = d['boundary_requests']
    if not d['provisional_evaluations'] == d['neural_candidates'] == requests or d['provisional_histories'] % 2:
        raise driver.InvalidReport(f'work mapping: {requests} boundary requests, {d["neural_candidates"]} candidates, '
                                   f'{d["provisional_evaluations"]} provisional evaluations; the H1 mapping needs one '
                                   'candidate check per request')
    work = dict(optimization=d['histories'] + d['continuation_histories'], boundary=d['boundary_histories'],
                certification_evaluation=d['provisional_histories'], correction=d['nested_histories'],
                commitment=d['provisional_histories']//2, network_evaluations=n['states_evaluated'],
                rows_updated=d['rows_updated'] + d['nested_rows_updated'], public_expansions=requests,
                interventions=d['neural_candidates'] - d['neural_accepted'], accepted=d['neural_accepted'])
    shares = {'optimization': work['optimization'] + work['boundary'],
              'certification.evaluation': work['certification_evaluation'], 'correction': work['correction'],
              'other': work['commitment']}
    return work, shares, n


def history_visits(work):
    """history_visits of design 5.2: the total and its components (every component exactly once)."""
    return dict(total=sum(work[k] for k in HISTORY_COMPONENTS), **{k: work[k] for k in HISTORY_COMPONENTS})


# --------------------------------------------------------------------------------------------- worker process
def dense_macs(weights):
    return int(sum(weights[f'{k}.weight'].shape[0]*weights[f'{k}.weight'].shape[1]
                   for k in ('shared', 'strategic', 'value', 'policy')))


def worker(spec_path, out_path):
    spec = json.loads(Path(spec_path).read_text())
    plan, network, seed, smoke = spec['plan'], spec['network'], spec['seed'], spec['smoke']
    game, conf = plan['game'], dict(plan['search'])
    conf.setdefault('tau', 1e-2)
    import native_provider
    from matched_cost_decompose import direct_policy
    module = native_provider.load_module()
    frozen = None
    if spec['frozen']:
        from neural_boundary import FrozenNetwork
        frozen = FrozenNetwork(spec['frozen'])                    # PyTorch loader built before the baseline
    meter = MemoryMeter()
    meter.set_baseline()
    t0 = time.perf_counter_ns()
    if spec['export']:
        with np.load(spec['export'], allow_pickle=False) as z:
            ex = driver.Export({k: z[k] for k in z.files})
        net = native_provider.from_export(ex, module)
        weights = {k: ex[f'w:{k}'] for k in native_provider.WEIGHTS}
        training = dict(rounds=json.loads(str(ex['meta']))['rounds'])
        del ex
    else:
        net = native_provider.from_frozen(frozen, module)
        weights = {k: v.numpy() for k, v in frozen.net.state_dict().items()}
        training = dict(rounds=frozen.rounds)
    macs = dense_macs(weights)
    del weights          # `frozen` stays alive: it was allocated before B0, so freeing it would offset the count
    direct = direct_policy(net, module, game)                     # F2 covariate, not charged
    net.reset_counters()
    search = module.Search(game, 'materialized', conf['horizon'], 'nested', nested_iterations=conf['iterations'],
                           adaptive=adaptive_config(conf))
    search.set_native_neural(net)
    setup_ns = time.perf_counter_ns() - t0
    setup_histories = int(search.work()['setup_histories'])
    budget = budget_of(plan)
    units, per_milli = GAMES[game]
    lifetime = Sequence()
    before = search.work()
    nat_before = net.counters()
    records = []
    for fit in range(1, conf['rows'] + 1):
        load_before = list(os.getloadavg())
        call = Call(kind='root', observation=0)
        start = meter.begin()
        a = time.perf_counter_ns()
        search.advance(conf['rounds_per_row'])
        b = time.perf_counter_ns()
        profile = search.stitch_accumulated()
        c = time.perf_counter_ns()
        call.memory = meter.end(start)
        w, nat = search.work(), net.counters()
        work, shares, n = work_units(before, w, nat_before, nat)
        before, nat_before = w, nat
        call.charge('inference', min(n['total_ns'], b - a))
        call.split_by_work(max(b - a - n['total_ns'], 0), shares)
        call.charge('stitching', c - b)
        call.work = work
        call.close(c - a)
        lifetime.add(call, meter.live())
        s0 = time.perf_counter_ns()
        exploit = float(module.exploit(game, profile))
        score_ns = time.perf_counter_ns() - s0
        prof = Profile()
        prof.add(call)
        records.append(record(spec, plan, game, units, per_milli, budget, lifetime, prof, fit, exploit, score_ns,
                              setup_ns, setup_histories, search.memory(), net, macs, direct, training, load_before,
                              meter))
    Path(out_path).write_text(json.dumps(records))


def record(spec, plan, game, units, per_milli, budget, lifetime, profile, fit, exploit, score_ns, setup_ns,
           setup_histories, memory, net, macs, direct, training, load_before, meter):
    calls = lifetime.calls
    ns = {k: sum(c.ns[k] for c in calls) for k in calls[0].ns}
    work = {}
    for c in calls:
        for k, v in c.work.items():
            work[k] = work.get(k, 0) + v
    l1_max = max(c.total_ns for c in calls)
    gates = dict(spec['gates'])
    gates['G-TIME'] = gates_mod.g_time()
    mem_calls = [c.memory for c in calls if c.memory]
    counted = bool(mem_calls)
    persistent = memory['strategic'] + memory['continuation_average'] + memory['blueprint'] + memory['replay_log']
    certifiable = (not spec['smoke'] and budget['certifiable'] and counted
                   and all(v['status'] in ('pass', 'not-applicable') for v in gates.values()))
    hist = history_visits(work)
    network = spec['network']
    return dict(
        schema='negamix.matched-cost/point/1', run_id=driver.identifier(plan), hypothesis='H1', game=RECORD_GAME[game],
        certifiable=bool(certifiable), smoke=bool(spec['smoke']),
        units=dict(exploitability=units, per_milli=per_milli, conversion='chart units; milli = 1e-3 chart units'),
        arm=dict(allocation='depth-first', envelope='fixed-rule', deployment_mode='root',
                 configuration_id='s0-defaults', tuning_split='evaluation', hyperparameters=plan['search'],
                 network=dict(id=network['id'], path=json.dumps(spec['provenance'], sort_keys=True),
                              sha256=spec['provenance'].get('sha256') or spec['provenance'].get('archive_sha256', ''),
                              architecture=dict(family='negamix-nnue', accumulator=network['width'][0],
                                                hidden=network['width'][1]),
                              parameters=int(net.parameter_bytes//8), parameter_bytes=int(net.parameter_bytes),
                              dense_macs_per_forward=macs, training=dict(training, seed=spec['seed']),
                              certificate=gates['G-NET']['evidence'].get('networks', {}).get(network['id'], {})
                              .get('stage'), status=network['status'])),
        provenance=dict(core_pin=spec['pins']['core'] or {}, extension_pin=spec['pins']['extension'],
                        best_first_pin=None, engine_version='0.1.0',
                        search_backend=dict(kind='native-c++', module='negamix_search_ext', precision='float64',
                                            range_mode='explicit'),
                        inference_backend=dict(kind='cpp-ext NativeReconstructor (extension 0.2.0)', native_cpp=True,
                                               python_dispatch_per_call=False),
                        harness=harness_provenance()),
        gates=gates, seeds=dict(training_seed=int(spec['seed']), resolver_seeds=[],
                                pair_key=f"{RECORD_GAME[game]}|{spec['seed']}|{fit}"),
        budget=dict(budget, value=fit, within_budget=(None if budget['decision_budget'] is None else
                                                      l1_max <= budget['decision_budget']['move_budget_ns'])),
        lifecycle=dict(level='L3', L1=dict(calls=len(calls), max_ns=l1_max, per_call_ns=dict(last=calls[-1].total_ns)),
                       L2=dict(calls=len(profile.calls), total_ns=profile.totals()['total_ns'],
                               total_work=profile.totals()['work']),
                       L3=dict(decisions=len(calls), sequence='root invocations carrying state (S0 rows)',
                               total_ns=sum(c.total_ns for c in calls),
                               live_bytes_after_each=[x for x in lifetime.live_after if x is not None])),
        deployed=dict(definition='complete-strategy-average', exploitability=exploit/per_milli, score_kind='single',
                      unchecked_network_values_deployed=0, direct_policy_exploitability=direct['exploitability']/per_milli,
                      direct_policy=dict(
                          exploitability=direct['exploitability']/per_milli,
                          definition='the frozen network\'s direct policy: no search, own reach 1 at the root',
                          construction_ns=int(direct['construction_ns']), inference=direct['inference'],
                          network_evaluations=int(direct['network_evaluations']),
                          dense_macs=int(direct['network_evaluations']*macs),
                          history_visits=0, charged_to_searched_arm=False),
                      delta_search=dict(
                          value=(exploit - direct['exploitability'])/per_milli,
                          definition='NC(searched) - NC(frozen direct policy), same exact scorer and units',
                          sign='negative: search lowered exploitability; positive: search raised it')),
        cost=dict(
            wall_ns=dict(total=sum(c.total_ns for c in calls), per_decision_max=l1_max, inference=ns['inference'],
                         optimization=ns['optimization'], allocation=ns['allocation'],
                         certification=dict(construction=ns['certification.construction'],
                                            evaluation=ns['certification.evaluation'],
                                            invalidation=ns['certification.invalidation']),
                         correction=ns['correction'], stitching=ns['stitching'], dispatch=ns['dispatch'],
                         other=ns['other'], estimated=sorted(set().union(*(c.estimated for c in calls)))),
            work=dict(history_visits=hist, network_evaluations=work['network_evaluations'],
                      accumulator_row_updates=0, dense_macs=work['network_evaluations']*macs,
                      rows_updated=work['rows_updated'], public_expansions=work['public_expansions'], resolves=0,
                      interventions=work['interventions']),
            memory=dict(live_allocated_bytes=(dict(start=mem_calls[-1]['start'], end=mem_calls[-1]['end'])
                                              if counted else None),
                        absolute_peak_allocated_bytes=meter.absolute_peak if counted else None,
                        incremental_peak_bytes=max(m['incremental_peak'] for m in mem_calls) if counted else None,
                        baseline='B0: after imports, before network and search construction',
                        engine_accounted=dict(memory, network=int(net.parameter_bytes)), persistent_bytes=int(persistent),
                        certificate_bytes=0, network_parameter_bytes=int(net.parameter_bytes),
                        inference_workspace_bytes=int(net.workspace_bytes)),
            pairing=dict(score_kind='single', cost_kind='deterministic')),
        certification=dict(certificates_built=0, construction_visits=0, decisions_served=len(calls), invalidations=0,
                           recertification_visits=0, accepted=work['accepted'], oracle_verified=True,
                           unsafe_acceptances=0),
        not_charged=dict(score_ns=int(score_ns), setup_ns=int(setup_ns), setup_history_visits=setup_histories,
                         setup_accumulator_row_updates=int(net.accumulator_updates), process_warmup_ns=0,
                         direct_policy_score_ns=int(direct['score_ns']), training=training),
        host=dict(cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0), load_before=load_before,
                  load_after=list(os.getloadavg()),
                  threads={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')},
                  repeat=int(spec.get('repeat', 0)), interleave_position=int(spec['interleave_position']),
                  allocation_counter=meter.available),
        h1_decomposition=None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--worker', nargs=2, metavar=('SPEC', 'OUT'))
    p.add_argument('plan', nargs='?')
    p.add_argument('out', nargs='?')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--gates-only', action='store_true', help='evaluate and write every gate (OUT is a JSON file)')
    p.add_argument('--repeats', type=int, default=1, help='interleaved timing repeats (ABBA order across networks)')
    args = p.parse_args(argv)
    if args.worker:
        worker(*args.worker)
        return 0
    if args.gates_only:
        report = gate_matrix(args.plan)
        Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
        print(json.dumps(report['status'], sort_keys=True))
        return 0 if report['all_pass'] else 3
    try:
        run(args.plan, args.out, smoke=args.smoke, repeats=args.repeats)
    except driver.Refusal as exc:
        print(json.dumps({'matched_cost': 'refused', 'exit': 3, 'reason': str(exc)}), file=sys.stderr)
        return 3
    except driver.InvalidReport as exc:
        print(json.dumps({'matched_cost': 'invalid', 'exit': 5, 'reason': str(exc)}), file=sys.stderr)
        return 5
    return 0


if __name__ == '__main__':
    sys.exit(main())
