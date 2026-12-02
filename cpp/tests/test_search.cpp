// SPDX-License-Identifier: BSL-1.0
// Native depth-limited recursive search: full-depth degeneration to the #73 backend (bitwise), procedural =
// materialized search backups (bitwise), brute-force counterfactual values, fixed-profile cut parity on the
// retained rows, typed contract control, resume and provenance, stitched deployment, nested equilibrium
// boundaries and the three-type zero-range control.
#include <cmath>
#include <cstdio>
#include <string_view>

#include "check.hpp"
#include "negamix/negamix.hpp"
#include "negamix/search/search.hpp"

using namespace negamix;
using namespace negamix::search;

template <class R>
std::vector<double> uniform(const ImplicitGame<R>& game) {
    std::vector<double> zeros(game.rows() * static_cast<std::size_t>(game.width()), 0.), p(zeros.size());
    normalize_policy(zeros.data(), p.data(), game.counts().data(), game.rows(), static_cast<std::size_t>(game.width()));
    return p;
}

template <class S>
std::vector<double> exported(const S& s, int which) {
    const std::size_t n = s.game().rows() * static_cast<std::size_t>(s.game().width());
    std::vector<double> a(n), b(n), c(n), d(n);
    std::vector<std::int64_t> clock(s.game().rows());
    s.export_state(a.data(), b.data(), c.data(), d.data(), clock.data());
    return which == 0 ? a : which == 1 ? b : which == 2 ? c : d;
}

template <class S1, class S2>
bool same_state(const S1& a, const S2& b) {
    for (int k = 0; k < 4; ++k)
        if (!bitwise_equal(exported(a, k), exported(b, k))) return false;
    return true;
}


template <class S>
bool same_work(const S& a, const S& b) {
    const auto x = a.work_state(), y = b.work_state();
    return bitwise_equal(x, y);
}

// Exact continuation of the same problem: uninterrupted 2N rounds = N rounds, full checkpoint (strategic arrays,
// clocks, rounds, evaluator accumulators and last solves, work counters), fresh object, N rounds. Bitwise in
// strategic state, both stitched deployments and work counts.
template <class S, class R>
bool resume_parity(const ImplicitGame<R>& game, const Horizon& horizon, const std::vector<double>& bp, SearchConfig cfg,
                   int rounds) {
    const std::size_t n = game.rows() * static_cast<std::size_t>(game.width());
    S a(game, horizon, bp, cfg);
    a.advance(rounds);
    S half(game, horizon, bp, cfg);
    half.advance(rounds / 2);
    std::vector<double> x(n), y(n), z(n), u(n);
    std::vector<std::int64_t> clock(game.rows());
    half.export_state(x.data(), y.data(), z.data(), u.data(), clock.data());
    const auto ev = half.evaluator_state();
    const auto wk = half.work_state();
    S c(game, horizon, bp, cfg);
    c.import_state(x.data(), y.data(), z.data(), u.data(), clock.data(), half.rounds());
    c.set_evaluator_state(ev.data(), ev.size());
    c.set_work_state(wk.data(), wk.size());
    c.advance(rounds - rounds / 2);
    if (!same_state(a, c) || !same_work(a, c)) return false;
    {
        // Sampling deployments between rounds is side-effect free (state and search work unchanged).
        S d(game, horizon, bp, cfg);
        std::vector<double> tmp(n);
        for (int k = 0; k < rounds; ++k) {
            d.advance(1);
            d.stitch(true, tmp.data());
            d.stitch(false, tmp.data());
        }
        if (!same_state(a, d) || !bitwise_equal(save_work(a.work()), save_work(d.work()))) return false;
    }
    std::vector<double> sa(n), sc(n);
    a.stitch(true, sa.data());
    c.stitch(true, sc.data());
    if (!bitwise_equal(sa, sc)) return false;
    if (a.stitch_accumulated(sa.data())) {
        c.stitch_accumulated(sc.data());
        if (!bitwise_equal(sa, sc)) return false;
    }
    return same_work(a, c);
}

// Complete-strategy averaging = brute-force average of the complete profiles used by the updates: per seat
// update, the prefix current policy plus each boundary state's continuation solve, own realization reach along
// the global parent chain, PDCFR+ fade. Bitwise, including zero-range types (random blueprints with exact zeros).
template <class R>
void averaging_parity(const R& rules, std::string_view name, Horizon horizon, int rounds, std::uint64_t seed) {
    ImplicitGame<R> game(rules);
    const auto w = static_cast<std::size_t>(game.width());
    const auto bp = seed ? random_policy(game.counts(), w, seed) : uniform(game);
    SearchConfig cfg;
    cfg.nested_iterations = 24;
    Solver<R, false, NestedEquilibrium<R, false>> s(game, horizon, bp, cfg);
    const auto& f = s.forest();
    std::vector<double> brute(game.rows() * w, 0.), sigma(game.rows() * w), own(game.rows());
    Work scratch;
    std::size_t zero_types = 0;
    for (int t = 1; t <= rounds; ++t) {
        s.begin_round();
        for (int seat = 0; seat < 2; ++seat) {
            const double* current = s.table().view().current;
            const auto batch = s.prepare(current, seat);
            for (const auto& r : batch)
                for (std::int32_t k = 0; k < r.state->types[seat]; ++k) zero_types += r.range[seat][k] == 0.;
            s.evaluator().evaluate(batch, s.responses(), scratch);
            s.evaluator().accumulate(batch, seat, s.rounds());
            std::copy(bp.begin(), bp.end(), sigma.begin());
            for (std::size_t i = 0; i < f.rows(); ++i)
                std::copy_n(current + i * w, w, sigma.data() + static_cast<std::size_t>(f.global_of()[i]) * w);
            for (std::size_t b = 0; b < s.evaluator().size(); ++b) s.evaluator().solver(b).deploy(sigma.data());
            const auto& parents = game.parents();
            for (std::size_t i = 0; i < game.rows(); ++i) {
                const Sequence q = parents[i];
                own[i] = q.info >= 0 ? own[static_cast<std::size_t>(q.info)] *
                                           sigma[static_cast<std::size_t>(q.info) * w + static_cast<std::size_t>(q.action)]
                                     : 1.;
            }
            const double fade = int_power((static_cast<double>(t) - 1.) / static_cast<double>(t), 5);
            for (std::size_t i = 0; i < game.rows(); ++i) {
                if (game.seats()[i] != seat) continue;
                for (std::size_t a = 0; a < w; ++a) brute[i * w + a] = fade * brute[i * w + a] + sigma[i * w + a] * own[i];
            }
            s.finish(seat);
        }
    }
    std::vector<double> expect(game.rows() * w), got(game.rows() * w);
    normalize_policy(brute.data(), expect.data(), game.counts().data(), game.rows(), w);
    CHECK(s.stitch_accumulated(got.data()));
    CHECK(bitwise_equal(expect, got));
    Procedural<R> exact(game);
    std::printf("%-7s %-6s complete-strategy average = brute force (bitwise), %d rounds, blueprint %s, zero-range "
                "type entries %zu, exploit %.6g\n",
                name.data(), horizon.label.c_str(), rounds, seed ? "random with zeros" : "uniform", zero_types,
                exact.exploit(got.data()));
}

// Full depth degenerates exactly to the #73 procedural backend at rounds 1, 2, 17 and 64.
template <class R>
void full_depth_parity(const R& rules, std::string_view name, std::vector<int> marks) {
    ImplicitGame<R> game(rules);
    const auto w = static_cast<std::size_t>(game.width());
    Procedural<R> reference(game);
    auto table = StrategicTable::uniform(game.counts(), w);
    const PredictiveDcfrPlus pdcfr{2.3, 0., 5};
    Solver<R, false, FixedProfile<R, false>> proc(game, full_horizon(), uniform(game));
    Solver<R, true, NoBoundary> mat(game, full_horizon(), uniform(game));
    int done = 0;
    for (int mark : marks) {
        reference.advance(table.view(), pdcfr, done, mark);
        proc.advance(mark - done);
        mat.advance(mark - done);
        done = mark;
        const std::size_t n = game.rows() * w;
        const auto v = table.view();
        CHECK(bitwise_equal(exported(proc, 0).data(), v.current, n));
        CHECK(bitwise_equal(exported(proc, 1).data(), v.regret, n));
        CHECK(bitwise_equal(exported(proc, 2).data(), v.average, n));
        CHECK(bitwise_equal(exported(proc, 3).data(), v.innovation, n));
        CHECK(same_state(proc, mat));
    }
    std::printf("%-7s full depth = #73 PDCFR+ bitwise at rounds", name.data());
    for (int m : marks) std::printf(" %d", m);
    std::printf("; histories/round %llu\n", static_cast<unsigned long long>(proc.work().histories / static_cast<unsigned long long>(done)));
}

// Brute-force counterfactual values agree with the search backup at full depth (tolerance) and the
// fixed-profile cut backup equals the uncut backup bitwise on the retained (prefix) rows.
template <class R>
void cut_parity(const R& rules, std::string_view name, Horizon horizon) {
    ImplicitGame<R> game(rules);
    const auto w = static_cast<std::size_t>(game.width());
    const auto p = random_policy(game.counts(), w, 7);
    Solver<R, false, FixedProfile<R, false>> full(game, full_horizon(), p);
    Solver<R, false, FixedProfile<R, false>> cut(game, horizon, p);
    Solver<R, true, FixedProfile<R, true>> cutm(game, horizon, p);
    Solver<R, false, FixedProfile<R, false, true>> typed(game, horizon, p);
    CHECK(!cut.forest().boundary().empty());
    const auto& f = cut.forest();
    for (int seat = 0; seat < 2; ++seat) {
        std::vector<double> qf(game.rows() * w), qc(f.rows() * w), qm(f.rows() * w), qt(f.rows() * w), pl(f.rows() * w);
        for (std::size_t i = 0; i < f.rows(); ++i)
            std::copy_n(p.data() + static_cast<std::size_t>(f.global_of()[i]) * w, w, pl.data() + i * w);
        full.seat_backup(p.data(), seat, qf.data());
        cut.seat_backup(pl.data(), seat, qc.data());
        cutm.seat_backup(pl.data(), seat, qm.data());
        typed.seat_backup(pl.data(), seat, qt.data());
        CHECK(bitwise_equal(qc, qm));
        double scale = 0., err = 0.;
        for (std::size_t i = 0; i < f.rows(); ++i) {
            CHECK(bitwise_equal(qf.data() + static_cast<std::size_t>(f.global_of()[i]) * w, qc.data() + i * w, w));
            for (std::size_t a = 0; a < w; ++a) {
                scale = std::max(scale, std::abs(qc[i * w + a]));
                err = std::max(err, std::abs(qc[i * w + a] - qt[i * w + a]));
            }
        }
        CHECK(err <= 1e-12 * std::max(scale, 1.));
        const auto brute = brute_counterfactual_values(game, p.data(), seat);
        double berr = 0.;
        for (std::size_t k = 0; k < qf.size(); ++k) berr = std::max(berr, std::abs(qf[k] - brute[k]));
        CHECK(berr <= 1e-12);
    }
    std::printf("%-7s %-6s fixed-profile cut q = uncut q on %zu prefix rows (bitwise), %zu boundary states, typed "
                "contract within 1e-12, brute-force CFVs within 1e-12\n",
                name.data(), horizon.label.c_str(), f.rows(), f.boundary().size());
}

// Procedural = materialized search with cut horizons and both exact boundaries; resume; provenance.
template <class R>
void topology_and_state(const R& rules, std::string_view name, Horizon horizon, int rounds, int nested) {
    ImplicitGame<R> game(rules);
    const auto w = static_cast<std::size_t>(game.width());
    const auto bp = uniform(game);
    {
        Solver<R, false, FixedProfile<R, false>> a(game, horizon, bp);
        Solver<R, true, FixedProfile<R, true>> b(game, horizon, bp);
        a.advance(rounds);
        b.advance(rounds);
        CHECK(same_state(a, b));
        CHECK(a.work().histories == b.work().histories);
    }
    SearchConfig cfg;
    cfg.nested_iterations = nested;
    Solver<R, false, NestedEquilibrium<R, false>> a(game, horizon, bp, cfg);
    Solver<R, true, NestedEquilibrium<R, true>> b(game, horizon, bp, cfg);
    a.advance(rounds);
    b.advance(rounds);
    CHECK(same_state(a, b));
    CHECK(a.work().nested_iterations == b.work().nested_iterations);
    std::vector<double> sa(game.rows() * w), sb(game.rows() * w);
    a.stitch(true, sa.data());
    b.stitch(true, sb.data());
    CHECK(bitwise_equal(sa, sb));
    {
        std::vector<double> ca(game.rows() * w), cb(game.rows() * w);
        CHECK(a.stitch_accumulated(ca.data()) && b.stitch_accumulated(cb.data()));
        CHECK(bitwise_equal(ca, cb));
    }
    for (std::size_t i = 0; i < game.rows(); ++i) {
        double total = 0.;
        for (std::int64_t k = 0; k < game.counts()[i]; ++k) total += sa[i * w + static_cast<std::size_t>(k)];
        CHECK(std::abs(total - 1.) < 1e-12);
    }
    Procedural<R> exact(game);
    const double e = exact.exploit(sa.data());
    {
        using ProcNested = Solver<R, false, NestedEquilibrium<R, false>>;
        using MatNested = Solver<R, true, NestedEquilibrium<R, true>>;
        using ProcProfile = Solver<R, false, FixedProfile<R, false>>;
        const bool r1 = resume_parity<ProcNested>(game, horizon, bp, cfg, rounds);
        const bool r2 = resume_parity<MatNested>(game, horizon, bp, cfg, rounds);
        const bool r3 = resume_parity<ProcProfile>(game, horizon, bp, cfg, rounds);
        CHECK(r1 && r2 && r3);
    }
    std::printf("%-7s %-6s procedural = materialized (profile and nested, %d rounds, nested %d), checkpoint resume bitwise; "
                "stitched exploit %.6g, nested gap max %.3g, solves %llu, cache hits %llu\n",
                name.data(), horizon.label.c_str(), rounds, nested, e, a.work().nested_gap_max,
                static_cast<unsigned long long>(a.work().nested_solves), static_cast<unsigned long long>(a.work().cache_hits));
}

void provenance() {
    games::Kuhn rules(13);
    ImplicitGame<games::Kuhn> game(rules);
    const auto bp = uniform(game);
    const auto w = static_cast<std::size_t>(game.width());
    Solver<games::Kuhn, false, FixedProfile<games::Kuhn, false>> shallow(game, balanced_horizon(game, 2), bp);
    shallow.advance(3);
    Solver<games::Kuhn, false, FixedProfile<games::Kuhn, false>> deep(game, full_horizon(), bp);
    const auto carried = deep.transfer_from(shallow, Reuse::compatible);
    CHECK(!carried.empty());
    const auto& f = shallow.forest();
    std::size_t compatible = 0;
    for (std::size_t j = 0; j < f.rows(); ++j) compatible += f.changed()[j] == 0;
    CHECK(carried.size() == compatible);
    const auto old_regret = exported(shallow, 1), new_regret = exported(deep, 1);
    std::vector<std::uint8_t> keep(game.rows(), 0);
    for (auto g : carried) keep[static_cast<std::size_t>(g)] = 1;
    for (std::size_t i = 0; i < game.rows(); ++i) {
        if (keep[i]) CHECK(bitwise_equal(old_regret.data() + i * w, new_regret.data() + i * w, w));
        else for (std::size_t a = 0; a < w; ++a) CHECK(new_regret[i * w + a] == 0.);
        CHECK((deep.clocks()[i] > 0) == (keep[i] != 0));
    }
    std::printf("kuhn13  d2->full compatible transfer carries %zu of %zu prefix rows (regret, average, innovation, clock)\n",
                carried.size(), f.rows());
}

// S3 hook: deepening one boundary state gives an unbalanced horizon that extends the prefix.
void unbalanced() {
    games::Leduc rules;
    ImplicitGame<games::Leduc> game(rules);
    const auto bp = uniform(game);
    const auto base = balanced_horizon(game, 2);
    Solver<games::Leduc, false, FixedProfile<games::Leduc, false>> old(game, base, bp);
    old.advance(4);
    const auto obs = old.forest().boundary()[0].observation;
    const auto h = deepen_at(game, base, obs);
    Solver<games::Leduc, true, NestedEquilibrium<games::Leduc, true>> fresh(game, h, bp, SearchConfig{16, 0., 0, true});
    CHECK(fresh.forest().rows() > old.forest().rows());
    for (const auto& b : fresh.forest().boundary()) CHECK(b.observation != obs);
    const auto carried = fresh.transfer_from(old, Reuse::policy);
    CHECK(carried.empty());
    fresh.advance(2);
    {
        // Heuristic `average` transfer: every newly active row takes the previous complete-strategy average.
        Solver<games::Leduc, false, NestedEquilibrium<games::Leduc, false>> shallow(game, base, bp, SearchConfig{16, 0., 0, true});
        shallow.advance(3);
        Solver<games::Leduc, false, NestedEquilibrium<games::Leduc, false>> deep(game, balanced_horizon(game, 4), bp,
                                                                                SearchConfig{16, 0., 0, true});
        const auto moved = deep.transfer_from(shallow, Reuse::average);
        CHECK(moved.size() == deep.forest().rows());
        const auto w = static_cast<std::size_t>(game.width());
        std::vector<double> cont(game.rows() * w, 0.);
        std::vector<std::uint8_t> mask(game.rows(), 0);
        shallow.continuation_average(cont.data(), mask.data());
        const auto avg = exported(deep, 2), old_avg = exported(shallow, 2);
        for (std::size_t i = 0; i < deep.forest().rows(); ++i) {
            const auto g = static_cast<std::size_t>(deep.forest().global_of()[i]);
            const bool was_prefix = shallow.forest().local_of()[g] >= 0;
            CHECK(mask[g] || was_prefix);
            CHECK(bitwise_equal(avg.data() + g * w, (was_prefix ? old_avg.data() : cont.data()) + g * w, w));
            CHECK(deep.clocks()[i] == (was_prefix ? 3 : shallow.rounds()));
        }
        for (std::size_t k = 0; k < game.rows() * w; ++k) CHECK(exported(deep, 1)[k] == 0.);
    }
    std::printf("leduc   d2 deepened at obs %d: %zu boundary states (was %zu), %zu prefix rows (was %zu)\n", obs,
                fresh.forest().boundary().size(), old.forest().boundary().size(), fresh.forest().rows(), old.forest().rows());
}

// Provisional evaluation before commit: with a tolerance no gap can meet, every provisional evaluation is rejected and
// the committed trajectory equals the always-solve trajectory bitwise (the provisional pass is pure wasted work); a
// loose tolerance accepts re-evaluated continuations and saves solves; checkpoints still resume bitwise.
void provisional() {
    using games::Leduc;
    ImplicitGame<Leduc> game{Leduc()};
    const auto bp = uniform(game);
    const auto round = predicate_horizon(game, [](const Leduc::State& s, int) { return s.round == 1; }, "round");
    SearchConfig base{32, 0., 0, true};
    SearchConfig never = base, loose = base;
    never.provisional_tolerance = 1e-300;
    loose.provisional_tolerance = 1e-3;
    Solver<Leduc, false, NestedEquilibrium<Leduc, false>> a(game, round, bp, base), b(game, round, bp, never),
        c(game, round, bp, loose);
    a.advance(8);
    b.advance(8);
    c.advance(8);
    CHECK(same_state(a, b));
    CHECK(b.work().provisional_evaluations > 0 && b.work().provisional_accepted == 0);
    CHECK(b.work().provisional_wasted == b.work().provisional_histories);
    CHECK(b.work().nested_solves == a.work().nested_solves);
    CHECK(c.work().provisional_accepted > 0 && c.work().nested_solves < a.work().nested_solves);
    const bool resumed = resume_parity<Solver<Leduc, false, NestedEquilibrium<Leduc, false>>>(game, round, bp, loose, 8);
    CHECK(resumed);
    std::printf("leduc   round  provisional evaluation: never-accept = always-solve (bitwise); tolerance 1e-3 accepts "
                "%llu of %llu, solves %llu vs %llu; checkpoint resume bitwise\n",
                static_cast<unsigned long long>(c.work().provisional_accepted),
                static_cast<unsigned long long>(c.work().provisional_evaluations),
                static_cast<unsigned long long>(c.work().nested_solves), static_cast<unsigned long long>(a.work().nested_solves));
}

// S4 adaptive budgets: for every rule, schedule, error budget and the typed (trembled) criterion, a tolerance that no
// evaluation meets reproduces the always-solve trajectory bitwise (reuse attempts and acceptance checks are pure extra
// work), and a realistic tolerance resumes bitwise from a checkpoint.
void adaptive_rules() {
    using games::Leduc;
    ImplicitGame<Leduc> game{Leduc()};
    const auto bp = uniform(game);
    const auto round = predicate_horizon(game, [](const Leduc::State& s, int) { return s.round == 1; }, "round");
    SearchConfig base{32, 0., 0, true};
    using S = Solver<Leduc, false, NestedEquilibrium<Leduc, false>>;
    S always(game, round, bp, base);
    always.advance(6);
    int variants = 0;
    for (int rule = 0; rule <= 5; ++rule)
        for (int variant = 0; variant < 4; ++variant) {
            SearchConfig c = base;
            c.budget_rule = rule;
            c.budget_low = 4;
            c.budget_high = 8;
            c.budget_check = 4;
            c.signal_threshold = rule == 2 ? .05 : rule == 4 ? 1. : rule == 5 ? .01 : 1e-3;
            c.accept_tolerance = 1e-300;
            if (variant == 1) c.tolerance_power = .5;
            if (variant == 2) c.error_budget = 1e-9;
            if (variant == 3) {
                c.tremble = 1e-3;
                c.tremble_tolerance = 1.;
            }
            S never(game, round, bp, c);
            never.advance(6);
            CHECK(same_state(always, never));
            CHECK(never.work().provisional_accepted == 0 && never.work().early_accepted == 0);
            CHECK(never.work().nested_iterations == always.work().nested_iterations);
            SearchConfig live = c;
            live.accept_tolerance = 1e-2;
            CHECK((resume_parity<S>(game, round, bp, live, 6)));
            ++variants;
        }
    std::printf("leduc   round  adaptive budgets: %d rule/schedule/typed variants: never-accept = always-solve (bitwise), "
                "tolerance 1e-2 checkpoint resume bitwise\n", variants);
}

// Three-type control: the zero-range deviation value is a selection, the one-sided limits are -1 and +1.
void zero_range() {
    ThreeType rules;
    ImplicitGame<ThreeType> game(rules);
    const auto bp = uniform(game);
    auto prefix = Forest<ThreeType>::prefix(game, balanced_horizon(game, 1));
    CHECK(prefix.boundary().size() == 1);
    const auto& b = prefix.boundary()[0];
    CHECK(b.types[0] == 3 && b.types[1] == 1);
    ContinuationSolver<ThreeType, false> solver(prefix, 0);
    SearchConfig cfg;
    cfg.nested_iterations = 64;
    Work work;
    const double one = 1.;
    auto type = [&](int t) { return b.type_of_channel[0][static_cast<std::size_t>(t)]; };
    auto run = [&](double a, double bb, double c) {
        double x[3];
        x[type(0)] = a;
        x[type(1)] = bb;
        x[type(2)] = c;
        solver.solve(x, &one, cfg, work);
        return solver.values(0)[static_cast<std::size_t>(type(1))];
    };
    const double at_zero = run(1., 0., 0.);
    CHECK(at_zero == 0.);  // rival indifferent: PDCFR+ keeps its uniform initialization, the half mixture
    for (double eps : {1e-2, 1e-4, 1e-6}) {
        CHECK(std::abs(run(1. - eps, eps, 0.) + 1.) < 1e-9);
        CHECK(std::abs(run(1. - eps, 0., eps) - 1.) < 1e-9);
    }
    std::printf("three-type control: B deviation value 0 at zero range (uniform selection), -1 with B present, "
                "+1 with C present, at eps 1e-2..1e-6\n");
}

int main() {
    using games::Kuhn, games::Leduc, games::LD6;
    full_depth_parity(Kuhn(3), "kuhn", {1, 2, 17, 64});
    full_depth_parity(Kuhn(13), "kuhn13", {1, 2, 17, 64});
    full_depth_parity(Leduc(), "leduc", {1, 2, 17, 64});
    full_depth_parity(LD6(), "ld6", {1, 2, 5});
    {
        ImplicitGame<Kuhn> k3(Kuhn(3)), k13(Kuhn(13));
        ImplicitGame<Leduc> leduc{Leduc()};
        ImplicitGame<LD6> ld6{LD6()};
        const auto round = predicate_horizon(leduc, [](const Leduc::State& s, int) { return s.round == 1; }, "round");
        for (int d : {1, 2}) cut_parity(Kuhn(3), "kuhn", balanced_horizon(k3, d));
        for (int d : {1, 2}) cut_parity(Kuhn(13), "kuhn13", balanced_horizon(k13, d));
        for (int d : {1, 2, 3, 4}) cut_parity(Leduc(), "leduc", balanced_horizon(leduc, d));
        cut_parity(Leduc(), "leduc", round);
        for (int d : {2, 4}) cut_parity(LD6(), "ld6", balanced_horizon(ld6, d));
        topology_and_state(Kuhn(3), "kuhn", balanced_horizon(k3, 1), 12, 32);
        topology_and_state(Kuhn(13), "kuhn13", balanced_horizon(k13, 2), 12, 32);
        topology_and_state(Leduc(), "leduc", round, 8, 32);
        topology_and_state(Leduc(), "leduc", balanced_horizon(leduc, 3), 6, 16);
        topology_and_state(LD6(), "ld6", balanced_horizon(ld6, 6), 2, 2);
    }
    {
        ImplicitGame<Kuhn> k3(Kuhn(3)), k13(Kuhn(13));
        ImplicitGame<Leduc> leduc{Leduc()};
        ImplicitGame<LD6> ld6{LD6()};
        const auto round = predicate_horizon(leduc, [](const Leduc::State& s, int) { return s.round == 1; }, "round");
        for (std::uint64_t seed : {0ULL, 11ULL}) {
            averaging_parity(Kuhn(3), "kuhn", balanced_horizon(k3, 1), 9, seed);
            averaging_parity(Kuhn(13), "kuhn13", balanced_horizon(k13, 2), 9, seed);
            averaging_parity(Leduc(), "leduc", round, 7, seed);
            averaging_parity(Leduc(), "leduc", balanced_horizon(leduc, 3), 7, seed);
        }
        averaging_parity(LD6(), "ld6", balanced_horizon(ld6, 4), 2, 5);
    }
    provenance();
    unbalanced();
    provisional();
    adaptive_rules();
    zero_range();
    return 0;
}
