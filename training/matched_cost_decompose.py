# SPDX-License-Identifier: BSL-1.0
"""H1 confound decomposition (design 5.6): network capacity against direct-policy quality, inference cost and exact
correction cost.

* `direct_policy`  F2: the network's own policy with own propagated ranges from the game root (native reconstruction
                   of the whole game), scored exactly; a covariate, never an H1 outcome.
* `record_stream`  the boundary requests one network's search issues (public state, both ranges, seat update),
                   captured with the pinned engine's observer in an untimed recording run.
* `microbenchmark` F3: every network evaluates the same recorded stream on the native path, interleaved repeats;
                   the only source of any inference-speed claim (ns per public-state forward).
* `replay`         F1/F4 at identical contexts: each network's candidate on every recorded request, exactly checked
                   (`Local.check`), corrected when rejected (`Local.solve`); acceptance and correction work.
* `shapley`        additive split of an end-to-end wall-time difference T(n) = E t_inf + K t_corr + R into
                   inference-price, evaluation-count, correction and remainder terms, averaged over both orders
                   (exact: the terms sum to the difference).
"""

import time

import numpy as np


def direct_policy(net, module, game):
    """Exact exploitability of the network's direct policy (no search): reconstruction from the root public state
    with own reach 1 for every type, over every information-set row of the game. Its construction cost is returned:
    construction_ns (wall time of the native reconstruction) and `inference`, the native provider's counter deltas
    (calls, queries, forwards, states_evaluated, inference_ns, total_ns)."""
    info = module.game_info(game)
    rows = np.arange(len(info['counts']), dtype=np.int64)
    roots = [o for o in range(len(info['paths'])) if len(info['paths'][o]) == 0]
    if len(roots) != 1:
        raise ValueError('direct policy needs one root public state')
    groups = np.asarray(info['groups'])
    T = int(groups[:, 1].max()) + 1
    query = dict(observation=int(roots[0]), channels0=np.arange(T), channels1=np.arange(T), rows=rows,
                 range0=np.ones(T), range1=np.ones(T))
    before = net.counters()
    t0 = time.perf_counter_ns()
    policy = net.reconstruct([query])[0][0]
    construction_ns = time.perf_counter_ns() - t0
    after = net.counters()
    t0 = time.perf_counter_ns()
    exploit = float(module.exploit(game, policy))
    inference = {k: int(after[k] - before[k]) for k in after if k != 'max_states'}
    return dict(exploitability=exploit, score_ns=time.perf_counter_ns() - t0, construction_ns=int(construction_ns),
                network_evaluations=inference['states_evaluated'], inference=inference)


def record_stream(module, net, game, conf, rounds):
    """Untimed recording run with the native provider: the boundary requests of every seat update."""
    adaptive = dict(rule=0, low=conf['check'], check=conf['check'], tolerance=conf['tau'], commitments=True,
                    neural=True, forget=True)
    search = module.Search(game, 'materialized', conf['horizon'], 'nested', nested_iterations=conf['iterations'],
                           adaptive=adaptive)
    search.set_native_neural(net)
    stream = []
    search.set_observer(lambda queries: stream.append([dict(observation=int(q['observation']),
                                                            range0=np.array(q['range0']),
                                                            range1=np.array(q['range1'])) for q in queries]))
    search.advance(rounds)
    return stream


def _layouts(module, game, horizon):
    local = module.Local(game, horizon)
    rows = {int(r['observation']): np.asarray(r['rows'], np.int64) for r in local.rows()}
    probe = module.Search(game, 'procedural', horizon, 'nested')
    boundary = {int(b['observation']): b for b in probe.info()['boundary']}
    return local, {o: dict(observation=o, channels0=np.asarray(boundary[o]['channels0'], np.int64),
                           channels1=np.asarray(boundary[o]['channels1'], np.int64), rows=rows[o]) for o in rows}


def microbenchmark(nets, module, game, horizon, stream, repeats=5):
    """Interleaved native evaluation of the identical stream by every network: median ns per forward."""
    _, layout = _layouts(module, game, horizon)
    batches = [[dict(layout[q['observation']], range0=q['range0'], range1=q['range1']) for q in batch]
               for batch in stream]
    samples = {name: [] for name in nets}
    order = list(nets)
    for r in range(repeats):
        for name in (order if r % 2 == 0 else order[::-1]):       # ABBA interleaving
            net = nets[name]
            net.reset_counters()
            for batch in batches:
                net.reconstruct(batch)
            c = net.counters()
            samples[name].append(c['inference_ns']/max(c['states_evaluated'], 1))
    return {name: dict(ns_per_forward=float(np.median(v)), samples=[float(x) for x in v],
                       forwards_per_pass=int(nets[name].counters()['states_evaluated']))
            for name, v in samples.items()}


def replay(net, module, game, conf, stream):
    """Candidate, exact check and correction on every recorded request, without feedback into a trajectory."""
    local, layout = _layouts(module, game, conf['horizon'])
    out = dict(requests=0, accepted=0, check_histories=0, correction_histories=0, correction_ns=0, unreached=0)
    for batch in stream:
        for q in batch:
            lay = layout[q['observation']]
            cand = net.reconstruct([dict(lay, range0=q['range0'], range1=q['range1'])])[0][0]
            chk = local.check(q['observation'], q['range0'], q['range1'], np.ascontiguousarray(cand))
            out['requests'] += 1
            out['check_histories'] += int(chk['histories'])
            if not np.isfinite(chk['gap']):
                out['unreached'] += 1
            elif chk['gap'] <= conf['tau']:
                out['accepted'] += 1
            else:
                t0 = time.perf_counter_ns()
                sol = local.solve(q['observation'], q['range0'], q['range1'], conf['iterations'], conf['tau'],
                                  conf['check'])
                out['correction_ns'] += time.perf_counter_ns() - t0
                out['correction_histories'] += int(sol['work']['nested_histories'])
    reached = out['requests'] - out['unreached']
    out['acceptance'] = out['accepted']/reached if reached else None
    return out


def shapley(a, b):
    """a, b: {E, t_inf, K, t_corr, R} (evaluations, ns per evaluation, interventions, ns per correction, remainder
    ns). Returns the four terms of T(b) - T(a) and their sum; exact by construction."""
    def total(x):
        return x['E']*x['t_inf'] + x['K']*x['t_corr'] + x['R']
    terms = dict(inference_price=.5*(a['E'] + b['E'])*(b['t_inf'] - a['t_inf']),
                 evaluation_count=.5*(a['t_inf'] + b['t_inf'])*(b['E'] - a['E']),
                 correction=(.5*(a['t_corr'] + b['t_corr'])*(b['K'] - a['K'])
                             + .5*(a['K'] + b['K'])*(b['t_corr'] - a['t_corr'])),
                 remainder=b['R'] - a['R'])
    terms['difference'] = total(b) - total(a)
    terms['sum'] = sum(terms[k] for k in ('inference_price', 'evaluation_count', 'correction', 'remainder'))
    return terms

