"""Regression tests for safe residual refinement. SPDX-License-Identifier: BSL-1.0."""

import numpy as np
import pytest

from generic_leduc_games import load_game
from generic_neural_tree import Node, best_responses, compile_tree
import negamix_nested as nn
from pinned_root import root_rows, security_lp
import residual as R


@pytest.fixture(scope='module')
def kuhn():
    g = load_game('kuhn')
    star = security_lp(g, 0).value
    nash = R.nash_profile(g)
    rows = root_rows(g, 0)
    table = R.worst_actions(g, star)
    return g, star, nash, rows, table


@pytest.fixture(scope='module')
def leduc():
    g = load_game('leduc')
    star = security_lp(g, 0).value
    nash = R.nash_profile(g)
    rows = root_rows(g, 0)
    table = R.worst_actions(g, star)
    return g, star, nash, rows, table


def random_profile(game, seed):
    rng = np.random.default_rng(seed)
    p = np.zeros((len(game.counts), game.data[-1]))
    for i, c in enumerate(game.counts):
        p[i, :c] = rng.dirichlet(np.ones(c))
    return p


@pytest.mark.parametrize('name', ['kuhn', 'leduc'])
def test_primitives_match_best_responses(name):
    g = load_game(name)
    for seed in range(3):
        p = random_profile(g, seed)
        br = best_responses(p, g.data)
        for seat in (0, 1):
            y, v = R.br_policy_value(p, g.data, seat)
            assert v == pytest.approx(br[seat], abs=1e-12)
            q = p.copy()
            q[g.seats == seat] = y[g.seats == seat]
            root = nn.full_values(g, q)[0]
            assert (1-2*seat)*root == pytest.approx(br[seat], abs=1e-12)
            value, mass = R.counterfactual_br(p, g.data, seat)
            first = (g.seats == seat) & (g.data[7][:, 0] < 0)
            assert value[first].sum() == pytest.approx(br[seat], abs=1e-12)
            assert np.all(mass[g.seats == seat] >= 0.)


@pytest.mark.parametrize('name', ['kuhn', 'leduc'])
def test_assembly_and_mixture_are_valid_witnesses(name):
    g = load_game(name)
    rows = root_rows(g, 0)
    top = R.root_ancestor(g, 0, rows)
    a, c = random_profile(g, 1), random_profile(g, 2)
    for k in range(len(rows)):
        w = R.assemble(top, a, c, [k])
        expect = a[rows].copy()
        expect[k] = c[rows[k]]
        np.testing.assert_allclose(w[rows], expect)
    w = R.assemble(top, a, c, range(len(rows)))
    np.testing.assert_allclose(w[g.seats == 0], c[g.seats == 0])
    Fa, Fc = R.opponent_value(g, a), R.opponent_value(g, c)
    for t in (.1, .5, .9):
        m = R.mix(g, 0, a, c, t)
        np.testing.assert_allclose(m[rows], (1-t)*a[rows] + t*c[rows], atol=1e-12)
        assert R.opponent_value(g, m) <= (1-t)*Fa + t*Fc + 1e-12       # convexity of F on segments


def test_type_losses_are_not_additive(kuhn):
    g, star, nash, rows, table = kuhn
    bad, k, a = R.corrupt(nash, rows, table, 'leak', .05)
    delta = R.phi(g, rows, bad) - star
    alone = R.type_losses(g, bad, star, mode='alone')
    marginal = R.type_losses(g, bad, star, mode='marginal')
    assert delta > 1e-3
    assert alone[k] < 1e-12            # the other rows can compensate the leak entirely
    assert marginal[k] > 1e-3          # but with them pinned, repairing row k recovers the loss


@pytest.mark.parametrize('kind', ['resolve', 'maxmargin'])
@pytest.mark.parametrize('name', ['kuhn', 'leduc'])
def test_gadget_equilibrium_is_safe_but_finite_iterates_are_not(name, kind, request):
    g, star, nash, rows, table = request.getfixturevalue(name)
    bad, _, _ = R.corrupt(nash, rows, table, 'leak', .05)
    unsafe = False
    for region in R.subgames(g):
        gad = R.resolve_gadget(g, region, bad, kind)
        if gad is None or len(gad.tops) < 2:
            continue
        # Exact gadget solution (independent LP): every margin is nonnegative.
        o = security_lp(gad.game, 0)
        q = R.behavior(gad.game, 0, o.plan, np.full((len(gad.game.counts), gad.game.data[-1]), .5))
        exact = R.gadget_strategy(gad, q, bad)
        assert R.margins(g, gad, exact).min() >= -1e-9
        assert R.opponent_value(g, exact) <= R.opponent_value(g, bad) + 1e-9
        trace, _ = R.solve_gadget(g, gad, bad, 256)
        unsafe |= any(t['min_margin'] < -1e-4 for t in trace)
    assert unsafe                       # some finite CFR+ average violates a safety constraint


def counterexample_game():
    """Root L/R; after L a continuation with a good and a bad action; after R a safe payoff.

    Payoffs are for seat 0 (the resolving seat). The opponent's single decision
    after R is payoff-irrelevant; it only gives the opponent a sequence space.
    """
    obs = np.zeros((3, 1))
    cont = Node(0, ((1., Node(-1, payoff=1.)), (1., Node(-1, payoff=-1.))), info='c', observation=1)
    safe = Node(1, ((1., Node(-1, payoff=.5)), (1., Node(-1, payoff=.5))), info='o', observation=2)
    root = Node(0, ((1., cont), (1., safe)), info='r', observation=0)
    return compile_tree(root, obs, 1.)


def test_complete_safe_root_resolve_can_worsen_pinned_loss():
    g = counterexample_game()
    rows = root_rows(g, 0)
    star = security_lp(g, 0).value
    bp = np.full((len(g.counts), g.data[-1]), .5)
    pF, FF = R.frozen_root_resolve(g, bp)
    assert FF < R.opponent_value(g, bp) - .2                     # complete strategy strictly better
    d_bp, d_F = R.phi(g, rows, bp) - star, R.phi(g, rows, pF) - star
    assert d_bp == pytest.approx(.25) and d_F == pytest.approx(.5)   # pinned root loss doubles
    # The tolerance guard rejects it: u(pF) = F(pF) >= phi(bp) for this blueprint.
    assert FF >= R.phi(g, rows, bp) - 1e-12


@pytest.mark.parametrize('name', ['kuhn', 'leduc'])
def test_bundle_matches_frozen_lp_and_never_exceeds_blueprint(name, request):
    g, star, nash, rows, table = request.getfixturevalue(name)
    for kind in ('flip', 'leak'):
        bad, _, _ = R.corrupt(nash, rows, table, kind)
        _, FF = R.frozen_root_resolve(g, bad)
        B = R.BundleGen(g, bad)
        B.run(40)
        assert B.best[0] <= R.opponent_value(g, bad) + 1e-12
        assert B.best[0] == pytest.approx(FF, abs=1e-6)
        assert R.opponent_value(g, B.witness) == pytest.approx(B.best[0], abs=1e-12)


def test_prior_seed_reproduces_the_blueprint(kuhn):
    g, star, nash, rows, table = kuhn
    bad, _, _ = R.corrupt(nash, rows, table, 'leak')
    gen = R.CFRGen(g, bad, 'cfr+', 'prior', prior=64)
    st = gen.stream.state
    live = gen.stream.layout.live
    from generic_neural_tree import policy
    np.testing.assert_allclose(policy(st.regrets, g.counts)[live], bad[live], atol=1e-12)
    avg = st.average[live]/np.maximum(st.weights[live, None], 1e-300)
    reach = st.weights[live] > 0
    np.testing.assert_allclose(avg[reach], bad[live][reach], atol=1e-12)


@pytest.mark.parametrize('rule', ['strict', 'anchored', 'absolute', 'union', 'ledger'])
@pytest.mark.parametrize('weights', [None, {'G': .4, 'P': .3, 'B': .3}])
def test_tolerance_rules_bound_deterioration(kuhn, rule, weights):
    g, star, nash, rows, table = kuhn
    eps = 1e-3
    for base in (nash, R.corrupt(nash, rows, table, 'leak')[0]):
        phi_bp = R.phi(g, rows, base)
        res = R.run(g, base, 'cfr+', rule, 3e4, eps=eps, weights=weights)
        prev = np.inf
        cache = {}
        for p in res.points:
            key = p.deployed.tobytes()
            if key not in cache:
                cache[key] = R.phi(g, rows, res._probs(p.deployed))
            d = cache[key]
            assert d - star <= p.upper + 1e-9                     # certified upper bound holds
            assert d <= phi_bp + eps + 1e-9                       # no consequential deterioration
            if rule == 'strict':
                assert d <= prev + 1e-12                          # monotone actual loss
            prev = d


def test_union_converges_with_constant_tolerance(kuhn):
    """Proposition T3: with a full-depth CFR stream, absolute admission eventually deploys
    the stream's root and Delta(deployed) <= F(xbar) - l* -> 0."""
    g, star, nash, rows, table = kuhn
    bad, _, _ = R.corrupt(nash, rows, table, 'flip')
    res = R.run(g, bad, 'cfr+', 'union', 3e5, eps=1e-3, weights={'G': .5, 'P': .5}, rowwise=False, trust=False)
    last = res.points[-1]
    assert last.upper < 1e-3
    assert R.phi(g, rows, res._probs(last.deployed)) - star <= last.upper + 1e-12


def test_mmd_moves_toward_equilibrium(kuhn):
    g, star, nash, rows, table = kuhn
    bad, _, _ = R.corrupt(nash, rows, table, 'flip')
    gen = R.MMDGen(g, bad, magnet='moving')
    before = R.opponent_value(g, gen.witness)
    gen.run(300)
    assert R.opponent_value(g, gen.witness) < before - .1


@pytest.mark.parametrize('kind', ['flip', 'leak'])
def test_absolute_rule_keeps_tolerated_deployments(kuhn, kind):
    """The limit l* + eps never shrinks, so with the deployed witness retained the certified
    upper bound of the deployed policy never increases across re-anchorings and rebases."""
    g, star, nash, rows, table = kuhn
    bad, _, _ = R.corrupt(nash, rows, table, kind)
    res = R.run(g, bad, 'cfr+', 'absolute', 1e5, eps=1e-5, weights={'G': .4, 'P': .3, 'B': .3})
    u = [p.u_deployed for p in res.points]
    assert all(b <= a + 1e-15 for a, b in zip(u, u[1:]))


def test_tolerance_slack_composes_as_continuation_allowance(kuhn):
    """Proposition D1: leaves saturated within split windows inflated by s keep F <= u + s;
    the unsplit allocation (each sharer gets the whole slack) violates it."""
    import residual_allowance as A
    g, star, nash, rows, table = kuhn
    bad, _, _ = R.corrupt(nash, rows, table, 'leak')
    for s in (0., 1e-3):
        for mode, levels in (('gap', 1), ('gap', 2), ('targeted', 1)):
            r = A.probe(g, bad, s, levels, samples=4, mode=mode)
            assert max(x['excess'] for x in r['samples']) <= s + 1e-10
    # An early CFR+ current iterate has slack at non-best opponent actions shared by regions.
    from root_decision import Stream
    start = np.where(nash >= 0., 0., 0.)
    for i, c in enumerate(g.counts):
        start[i, :c] = 1./c
    early = Stream(g, start, 'cfr+')
    early.run(16)
    for mode, levels in (('gap', 1), ('targeted', 1)):
        r = A.probe(g, early.current, 0., levels, samples=6, mode=mode)
        assert max(x['excess'] for x in r['samples']) <= 1e-10
    r = A.probe(g, early.current, 0., 1, samples=6, mode='unsplit')
    assert max(x['excess'] for x in r['samples']) > 1e-3


def test_per_type_bounds_are_valid_and_repair_rare_error():
    """U_i >= exact marginal loss M_i for every type; the bundle repairs a rare-type blunder."""
    from residual_inputs import RARE
    g = load_game_any('kuhn13rare')
    star = security_lp(g, 0).value
    rows = root_rows(g, 0)
    nash = R.nash_profile(g)
    k = RARE['rank']
    bad = nash.copy()
    bad[rows[k]] = 0.
    bad[rows[k], 0] = 1.
    assert R.phi(g, rows, bad) - star > 1e-3
    res = R.run(g, bad, 'none', 'absolute', 2e5, eps=1e-5, weights={'B': 1.}, type_tol=1e-6)
    last = res.points[-1]
    q = bad.copy()
    q[rows] = last.deployed
    exact = R.type_losses(g, q, star)
    assert np.all(np.array(last.type_upper) >= exact - 1e-9)
    assert last.deployed[k, 0] < 1e-6 and R.phi(g, rows, q) - star < 1e-9
    assert last.type_upper[k] < 1e-6


def load_game_any(name):
    from residual_inputs import load_game as lg
    return lg(name)


@pytest.mark.parametrize('rule', ['anchored', 'union'])
def test_guarantee_holds_relative_to_each_new_anchor(kuhn, rule):
    """After a certified anchor replacement the retained deployment must still satisfy
    phi(d_t) <= phi(a_t) + eps for the *current* anchor (anchored part of the limit), and
    anchors must improve strictly in actual phi."""
    g, star, nash, rows, table = kuhn
    eps = 1e-3
    bad, _, _ = R.corrupt(nash, rows, table, 'flip')
    gen = R.generator(g, bad, 'cfr+')
    res = R.Residual(g, bad, gen, rule, eps, {'G': .4, 'P': .3, 'B': .3})
    phi = lambda root: R.phi(g, rows, res._probs(root))
    anchors = [phi(res.anchor)]
    size = 1.
    while res.total() < 5e4:
        if not res.step(max(1, int(size))):
            break
        size *= 1.25
        a = phi(res.anchor)
        if a != anchors[-1]:
            assert a < anchors[-1] + 1e-12            # strict certified improvement of the anchor
            anchors.append(a)
        d = phi(res.deployed)
        limit = a + eps if rule == 'anchored' else max(a + eps, star + eps)
        assert d <= limit + 1e-9
    assert len(anchors) >= 2                          # the fixture exercises at least one replacement
