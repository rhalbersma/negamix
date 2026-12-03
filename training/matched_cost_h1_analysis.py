# SPDX-License-Identifier: BSL-1.0
"""H1 anchors, confound decomposition (design 5.6) and summary for KP3/KP13 (design 9, H1).

    python matched_cost_h1_analysis.py anchors   PLAN OUT_DIR
    python matched_cost_h1_analysis.py decompose PLAN RECORD_DIR OUT.json [--target 1.0]
    python matched_cost_h1_analysis.py summary   PLAN RECORD_DIR ANCHOR_DIR DECOMPOSITION.json OUT.json [--target 1.0]

* anchors    REF full depth (no boundary) and depth-limited stored mode (the exact nested boundary, no network: zero
             inference, all correction), on the plan's game, horizon and row schedule. Each runs in its own subprocess
             under the counting allocator, as the H1 workers do. Their work is the engine's own counters; the 5.2
             mapping audited by G-WORK covers the networked H1 configuration only, so anchor work is labelled
             `mapping: engine counters (anchor; not covered by the G-WORK audit)`.
* decompose  per training seed: each network's recorded boundary-request stream up to the row at which its own
             end-to-end trajectory first reaches the target; the F3 inference-only microbenchmark of both networks on
             each stream (ABBA, 5 repeats); F1/F4 fixed-context replay of both networks on both streams; the
             two-order Shapley split of the end-to-end wall-time difference at the target. Untimed recording runs
             are never scored.
* summary    per (network, seed): the zero-search point (frozen direct policy) prepended to every convergence curve,
             the signed Delta_search per row, target crossings (measured rows only, no interpolation), the median
             and range over interleaved repeats, acceptance, and the anchors and decomposition alongside.
             Certified (128/32) and exploratory (256/64) networks are labelled; each network is compared with its
             own direct policy, so checkpoint quality is never read as search efficiency.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import matched_cost_h1 as h1
import native_s0_driver as driver
from matched_cost_memory import MemoryMeter, build_counter, counter_environment

ROOT = Path(__file__).resolve().parent.parent
ANCHOR_SCHEMA = 'negamix.matched-cost/h1-anchor/1'
DECOMP_SCHEMA = 'negamix.matched-cost/h1-decomposition/1'
SUMMARY_SCHEMA = 'negamix.matched-cost/h1-summary/1'
ANCHORS = ('ref-full-depth', 'stored-nested')


# --------------------------------------------------------------------------------------------- anchors
def anchor_search(module, game, conf, kind):
    if kind == 'ref-full-depth':
        return module.Search(game, 'materialized', 'full')
    if kind == 'stored-nested':
        return module.Search(game, 'materialized', conf['horizon'], 'nested', nested_iterations=conf['iterations'],
                             nested_tolerance=conf['tau'], nested_check=conf['check'])
    raise ValueError(kind)


ANCHOR_COUNTERS = ('histories', 'continuation_histories', 'boundary_histories', 'provisional_histories',
                   'nested_histories')


def anchor_worker(spec_path, out_path):
    spec = json.loads(Path(spec_path).read_text())
    game, conf, kind = spec['game'], spec['search'], spec['kind']
    import native_provider
    module = native_provider.load_module()
    meter = MemoryMeter()
    meter.set_baseline()
    t0 = time.perf_counter_ns()
    search = anchor_search(module, game, conf, kind)
    setup_ns = time.perf_counter_ns() - t0
    w0 = search.work()
    rows, wall, peak = [], 0, None
    for fit in range(1, conf['rows'] + 1):
        start = meter.begin()
        a = time.perf_counter_ns()
        search.advance(conf['rounds_per_row'])
        profile = search.stitch_accumulated()          # complete-strategy average (depth-limited)
        if profile is None:
            profile = search.stitch(True)                 # full depth: the average strategy of the whole game
        wall += time.perf_counter_ns() - a
        m = meter.end(start)
        w = search.work()
        work = {k: int(w.get(k, 0) - w0.get(k, 0)) for k in ANCHOR_COUNTERS}
        exploit = float(module.exploit(game, profile))
        rows.append(dict(row=fit, rounds=fit*conf['rounds_per_row'], exploitability=exploit/spec['per_milli'],
                         wall_ns=wall, history_visits=sum(work.values()), work=work,
                         absolute_peak_allocated_bytes=(m['absolute_peak'] if m else None),
                         load=list(os.getloadavg())))
    Path(out_path).write_text(json.dumps(dict(
        schema=ANCHOR_SCHEMA, kind=kind, game=game, search=conf, setup_ns=setup_ns,
        allocation_counter=meter.available, cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0),
        threads={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')},
        mapping='engine counters (anchor; not covered by the G-WORK audit)', memory_baseline='B0: after imports',
        harness=h1.harness_provenance(), rows=rows)))


def anchors(plan_path, out_dir, scratch=None):
    plan = h1.load_plan(plan_path)
    scratch = Path(scratch or tempfile.mkdtemp(prefix='matched-cost-anchors-'))
    try:
        counter = build_counter(scratch/'alloc_counter.so')
    except (RuntimeError, subprocess.CalledProcessError):
        counter = None
    env = counter_environment(counter) if counter else dict(os.environ)
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('OMP_NUM_THREADS', '1')
    out = []
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for kind in ANCHORS:
        spec = scratch/f'{kind}.json'
        spec.write_text(json.dumps(dict(game=plan['game'], search=plan['search'], kind=kind,
                                        per_milli=h1.GAMES[plan['game']][1])))
        target = Path(out_dir)/f"anchor-{plan['game']}-{kind}.json"
        subprocess.run([sys.executable, str(Path(__file__)), 'anchor-worker', str(spec), str(target)], check=True,
                       env=env, cwd=str(ROOT/'training'))
        out.append(target)
    return out


# --------------------------------------------------------------------------------------------- records
def load_records(record_dir, game):
    out = {}
    for p in sorted(Path(record_dir).glob(f'h1-{game}-*.json')):
        r = json.loads(p.read_text())
        key = (r['arm']['network']['id'], r['seeds']['training_seed'])
        out.setdefault(key, {}).setdefault(r['host']['repeat'], []).append(r)
    for reps in out.values():
        for rs in reps.values():
            rs.sort(key=lambda r: r['budget']['value'])
    return out


def crossing(rows, target):
    """First measured row with exploitability <= target (None: censored)."""
    for r in rows:
        if r['deployed']['exploitability'] <= target:
            return r['budget']['value']
    return None


def median_range(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return dict(median=float(statistics.median(values)), min=float(min(values)), max=float(max(values)),
                n=len(values))


# --------------------------------------------------------------------------------------------- decomposition
def decompose(plan_path, record_dir, out_path, target=1.0, scratch=None, bench_repeats=5):
    from matched_cost_decompose import microbenchmark, record_stream, replay, shapley
    from matched_cost_ladder import prepare
    import native_provider
    plan = h1.load_plan(plan_path)
    game, conf = plan['game'], dict(plan['search'])
    module = native_provider.load_module()
    scratch = Path(scratch or tempfile.mkdtemp(prefix='matched-cost-decompose-'))
    records = load_records(record_dir, game)
    ids = [n['id'] for n in plan['networks']]
    per_seed = {}
    for seed in plan['seeds']:
        nets, rows = {}, {}
        for n in plan['networks']:
            p = prepare(n['id'], seed, n['seeds'][str(seed)], game, plan['controller'], scratch, module)
            with np.load(p['export'], allow_pickle=False) as z:
                nets[n['id']] = native_provider.from_export(driver.Export({k: z[k] for k in z.files}), module)
            reps = records[(n['id'], seed)]
            row = crossing(reps[min(reps)], target)
            if any(crossing(rs, target) != row for rs in reps.values()):
                raise driver.InvalidReport('target crossing differs between repeats of one trajectory')
            rows[n['id']] = row
        if any(r is None for r in rows.values()):
            per_seed[str(seed)] = dict(status='censored', target_rows=rows)
            continue
        streams = {i: record_stream(module, nets[i], game, conf, rows[i]*conf['rounds_per_row']) for i in ids}
        bench = {i: microbenchmark(nets, module, game, conf['horizon'], streams[i], repeats=bench_repeats)
                 for i in ids}
        replays = {f'{n}@{s}': replay(nets[n], module, game, conf, streams[s]) for s in ids for n in ids}
        terms = {}
        for i in ids:
            rs = [reps[rows[i] - 1] for reps in records[(i, seed)].values()]
            wall = statistics.median(r['cost']['wall_ns']['total'] for r in rs)
            corr = statistics.median(r['cost']['wall_ns']['correction'] for r in rs)
            r0 = rs[0]
            E, K = r0['cost']['work']['network_evaluations'], r0['cost']['work']['interventions']
            t_inf = statistics.mean(bench[s][i]['ns_per_forward'] for s in ids)
            t_corr = corr/K if K else 0.
            terms[i] = dict(E=E, t_inf=t_inf, K=K, t_corr=t_corr, R=wall - E*t_inf - K*t_corr, T=wall,
                            target_row=rows[i], wall_repeats=[r['cost']['wall_ns']['total'] for r in rs])
        a, b = ids[0], ids[1]
        split = shapley(terms[a], terms[b])
        largest = max(('inference_price', 'evaluation_count', 'correction', 'remainder'),
                      key=lambda k: abs(split[k]))
        per_seed[str(seed)] = dict(
            status='measured', target_rows=rows, stream_requests={i: sum(len(b) for b in streams[i]) for i in ids},
            microbenchmark=bench, replay=replays, inputs=terms, shapley=dict(split, a=a, b=b, largest_term=largest),
            mac_ratio=(records[(b, seed)][0][0]['arm']['network']['dense_macs_per_forward']
                       / records[(a, seed)][0][0]['arm']['network']['dense_macs_per_forward']),
            ns_ratio=statistics.mean(bench[s][b]['ns_per_forward']/bench[s][a]['ns_per_forward'] for s in ids))
    out = dict(schema=DECOMP_SCHEMA, game=game, target=target, definition='design 5.6: T(n) = E t_inf + K t_corr + R; '
               't_inf from the F3 microbenchmark (mean over both recorded streams), K = interventions, t_corr = '
               'correction wall / K, T = median end-to-end wall over repeats at the first row reaching the target',
               per_seed=per_seed, harness=h1.harness_provenance(),
               host=dict(cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0), load=list(os.getloadavg())))
    Path(out_path).write_text(json.dumps(out, indent=1, default=float))
    return out


# --------------------------------------------------------------------------------------------- summary
def curve(rs, direct):
    """The convergence curve with its zero-search point first (the frozen direct policy at zero search work; its
    own inference cost is reported, never charged to the searched arm)."""
    zero = dict(row=0, rounds=0, exploitability=direct['exploitability'], delta_search=0., wall_ns=0,
                history_visits=0, direct_policy_construction_ns=direct['construction_ns'],
                network_evaluations=direct['network_evaluations'], point='zero-search (frozen direct policy)')
    pts = [zero]
    for r in rs:
        c = r['cost']
        pts.append(dict(row=r['budget']['value'], rounds=r['budget']['value']*r['arm']['hyperparameters']['rounds_per_row'],
                        exploitability=r['deployed']['exploitability'],
                        delta_search=r['deployed']['delta_search']['value'], wall_ns=c['wall_ns']['total'],
                        history_visits=c['work']['history_visits']['total'],
                        interventions=c['work']['interventions'], expansions=c['work']['public_expansions'],
                        absolute_peak_allocated_bytes=c['memory']['absolute_peak_allocated_bytes']))
    return pts


def summary(plan_path, record_dir, anchor_dir, decomposition_path, out_path, target=1.0):
    plan = h1.load_plan(plan_path)
    game = plan['game']
    targets = (10., 1., .1, .01)
    records = load_records(record_dir, game)
    status = {n['id']: n['status'] for n in plan['networks']}
    cells = []
    for (net, seed), reps in sorted(records.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        base = reps[min(reps)]
        direct = base[0]['deployed']['direct_policy']
        if any([r['deployed']['exploitability'] for r in rs] != [r['deployed']['exploitability'] for r in base]
               for rs in reps.values()):
            raise driver.InvalidReport(f'{net}/{seed}: exploitability differs between repeats')
        pts = curve(base, direct)
        last = base[-1]
        window = [r['deployed']['exploitability'] for r in base[len(base)//2:]]
        crossings = {}
        for t in targets:
            row = crossing(base, t)
            crossings[str(t)] = dict(
                direct_policy_reaches=direct['exploitability'] <= t, searched_row=row,
                wall_ns=(median_range([rs[row - 1]['cost']['wall_ns']['total'] for rs in reps.values()])
                         if row else None),
                history_visits=base[row - 1]['cost']['work']['history_visits']['total'] if row else None)
        ex = last['cost']['work']['public_expansions']
        cells.append(dict(
            network=net, status=status[net], seed=seed, repeats=len(reps),
            certifiable=all(r['certifiable'] for rs in reps.values() for r in rs),
            parameters=base[0]['arm']['network']['parameters'],
            dense_macs_per_forward=base[0]['arm']['network']['dense_macs_per_forward'],
            training_rounds=base[0]['arm']['network']['training']['rounds'],
            direct_policy=dict(exploitability=direct['exploitability'], construction_ns=direct['construction_ns'],
                               network_evaluations=direct['network_evaluations']),
            delta_search=dict(min=min(p['delta_search'] for p in pts[1:]), final=pts[-1]['delta_search'],
                              rows_negative=sum(p['delta_search'] < 0 for p in pts[1:]), rows=len(pts) - 1),
            searched=dict(final=last['deployed']['exploitability'], best=min(p['exploitability'] for p in pts[1:]),
                          window_worst=max(window), window_rows=[base[len(base)//2]['budget']['value'],
                                                                 last['budget']['value']]),
            acceptance=dict(expansions=ex, interventions=last['cost']['work']['interventions'],
                            accepted=ex - last['cost']['work']['interventions'],
                            rate=(ex - last['cost']['work']['interventions'])/ex if ex else None),
            final_cost=dict(wall_ns=median_range([rs[-1]['cost']['wall_ns']['total'] for rs in reps.values()]),
                            history_visits=last['cost']['work']['history_visits'],
                            wall_split=last['cost']['wall_ns'],
                            absolute_peak_allocated_bytes=last['cost']['memory']['absolute_peak_allocated_bytes'],
                            network_parameter_bytes=last['cost']['memory']['network_parameter_bytes'],
                            per_decision_max_ns=max(r['cost']['wall_ns']['per_decision_max']
                                                    for rs in reps.values() for r in rs)),
            targets=crossings, curve=pts))
    anchors_out = {}
    for kind in ANCHORS:
        p = Path(anchor_dir)/f'anchor-{game}-{kind}.json'
        if p.exists():
            a = json.loads(p.read_text())
            rows = a['rows']
            anchors_out[kind] = dict(
                mapping=a['mapping'], final=rows[-1],
                targets={str(t): next((dict(row=r['row'], wall_ns=r['wall_ns'], history_visits=r['history_visits'])
                                       for r in rows if r['exploitability'] <= t), None) for t in targets},
                curve=[dict(row=r['row'], exploitability=r['exploitability'], wall_ns=r['wall_ns'],
                            history_visits=r['history_visits']) for r in rows])
    decomposition = json.loads(Path(decomposition_path).read_text()) if decomposition_path else None
    paired = {}
    for seed in plan['seeds']:
        arms = {c['network']: c for c in cells if c['seed'] == seed}
        paired[str(seed)] = {n: dict(wall_ns_to_target=(c['targets'][str(target)]['wall_ns'] or {}).get('median'),
                                     searched_row=c['targets'][str(target)]['searched_row'],
                                     direct_policy_reaches=c['targets'][str(target)]['direct_policy_reaches'])
                             for n, c in arms.items()}
    winners = {min(((n, v['wall_ns_to_target']) for n, v in arms.items() if v['wall_ns_to_target'] is not None),
                   key=lambda kv: kv[1], default=(None,))[0] for arms in paired.values()}
    all_cert = all(c['certifiable'] for c in cells)
    exploratory = sorted({c['network'] for c in cells if c['status'] != 'certified'})
    out = dict(schema=SUMMARY_SCHEMA, game=game, primary_target=target, plan=dict(search=plan['search'],
               decision_budget=plan.get('decision_budget'), seeds=plan['seeds']),
               cells=cells, anchors=anchors_out, decomposition=decomposition,
               paired=dict(per_seed=paired, seeds_agree=len(winners) == 1, winner=(winners.pop() if len(winners) == 1
                                                                                   else None),
                           comparison=('exploratory: ' + ', '.join(exploratory) + ' not controller-certified'
                                       if exploratory else 'certified'),
                           status='active' if all_cert and len(paired) >= 2 else 'inactive (no verdict)'),
               harness=h1.harness_provenance())
    Path(out_path).write_text(json.dumps(out, indent=1, default=float))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'anchor-worker':
        anchor_worker(argv[1], argv[2])
        return 0
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('command', choices=('anchors', 'decompose', 'summary'))
    p.add_argument('args', nargs='+')
    p.add_argument('--target', type=float, default=1.0)
    a = p.parse_args(argv)
    if a.command == 'anchors':
        anchors(*a.args)
    elif a.command == 'decompose':
        decompose(*a.args, target=a.target)
    else:
        summary(*a.args, target=a.target)
    return 0


if __name__ == '__main__':
    sys.exit(main())
