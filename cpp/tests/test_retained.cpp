// SPDX-License-Identifier: BSL-1.0
// S10d'.1: Brown-style negative-regret retention (C) against the unmodified clipped control (A).
//
// For every game, schedule and nu in {1, 1/2}, A and C run side by side from the same state and
// are compared after every round with memcmp: current (predictive) policies, [R~]_+ == Q,
// innovations, average accumulators and clocks. A difference confined to the sign of a zero is
// counted and reported instead of failing; anything else fails.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "check.hpp"
#include "negamix/negamix.hpp"
#include "negamix/retained_mia.hpp"
#include "negamix/retained_optimizer.hpp"

using namespace negamix;

namespace {

std::size_t signed_zero_cases = 0;
std::uint64_t guard_rounds = 0, guard_interventions = 0, guard_monotone = 0;

// Bitwise comparison that tolerates (and counts) only +0 / -0 differences.
void same(const double* a, const double* b, std::size_t n, const char* what, std::string_view where) {
    if (std::memcmp(a, b, n * sizeof(double)) == 0) return;
    for (std::size_t k = 0; k < n; ++k) {
        if (std::memcmp(a + k, b + k, sizeof(double)) == 0) continue;
        if (a[k] == 0. && b[k] == 0.) {
            ++signed_zero_cases;
            std::printf("  sign of zero: %s %.*s [%zu]\n", what, static_cast<int>(where.size()), where.data(), k);
            continue;
        }
        std::fprintf(stderr, "parity mismatch: %s %.*s [%zu]: %.17g vs %.17g\n", what,
                     static_cast<int>(where.size()), where.data(), k, a[k], b[k]);
        std::exit(1);
    }
}

// How often the retained branches fire: R~ going non-positive, Brown's reset (R~ < 0, g > 0) and
// R~ < 0 carried, summed over rounds.
struct Coverage {
    std::size_t drops = 0, resets = 0, carried = 0;
    double most_negative = 0.;

    void observe(const std::vector<double>& before, const RetainedView& v, std::span<const std::int64_t> counts) {
        const std::size_t w = v.state.width;
        for (std::size_t i = 0; i < counts.size(); ++i)
            for (std::size_t a = 0; a < static_cast<std::size_t>(counts[i]); ++a) {
                const double old = before[i * w + a], now = v.state.regret[i * w + a];
                drops += old >= 0. && now < 0.;
                resets += old < 0. && now > 0.;
                carried += now < 0.;
                most_negative = std::min(most_negative, now);
            }
    }
};

// Both runs start from the same policy: uniform (seed 0) or a random interior-and-boundary policy,
// which moves every game (matching pennies included) off its equilibrium.
void start(StrategyView a, StrategyView c, const std::vector<std::int64_t>& counts, std::uint64_t seed) {
    if (!seed) return;
    const auto p = random_policy(counts, a.width, seed);
    std::copy(p.begin(), p.end(), a.current);
    std::copy(p.begin(), p.end(), c.current);
}

// Seed 11 also writes the same random proposal into both current policies before every second
// round, as the closed loop writes a neural proposal between batches. It drives the guard off
// its preferred rule and into the monotone fallback.
constexpr std::uint64_t proposing = 11;

void propose(StrategyView a, StrategyView c, const std::vector<std::int64_t>& counts, std::uint64_t seed,
             std::int64_t t) {
    if (seed != proposing || t % 2) return;
    start(a, c, counts, 1000 + static_cast<std::uint64_t>(t));
}

const char* start_name(std::uint64_t seed) { return seed == 0 ? "uniform" : (seed == proposing ? "propose" : "random"); }

void compare_state(StrategyView a, const RetainedView& c, std::string_view where) {
    const std::size_t n = a.rows * a.width;
    std::vector<double> clipped(n);
    clipped_from_retained({c.state.regret, n}, clipped);
    same(a.current, c.state.current, n, "policy", where);
    same(a.regret, clipped.data(), n, "positive regret", where);
    same(a.average, c.state.average, n, "average", where);
    same(a.innovation, c.state.innovation, n, "innovation", where);
}

// Rows whose prediction Z = [d Q + lambda g]_+ has zero mass (regret matching's uniform fallback),
// recomputed independently from each representation: from Q for A and from [R~]_+ for C.
template <int Kind>
std::size_t zero_mass_rows(const double* regret, bool retained, const double* innovation,
                           std::span<const std::int64_t> counts, std::size_t w, const Schedule<Kind>& schedule,
                           std::int64_t rt) {
    const double pf = Kind >= 3 ? discount(rt, schedule.alpha, schedule.damping) : 1.;
    std::size_t rows = 0;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        double mass = 0.;
        for (std::size_t a = 0; a < static_cast<std::size_t>(counts[i]); ++a) {
            const double q = retained ? positive_part(regret[i * w + a]) : regret[i * w + a];
            const double g = innovation[i * w + a];
            double z = q;
            if constexpr (Kind == 3) z = pf * q + g;
            if constexpr (Kind == 4) z = pf * q + (0.5 * pf) * g;
            mass += numba_max(0., z);
        }
        rows += !(mass > 0.);
    }
    return rows;
}

template <class Backend, int Kind>
void unguarded(Backend& control, Backend& retained, const Schedule<Kind>& schedule, double nu, int rounds,
               std::uint64_t seed, std::string_view label) {
    const auto& game = control.game();
    const auto w = static_cast<std::size_t>(game.width());
    auto a = StrategicTable::uniform(game.counts(), w), c = StrategicTable::uniform(game.counts(), w);
    start(a.view(), c.view(), game.counts(), seed);
    const RetainedView v{c.view(), {nu}};
    retained_from_clipped({a.view().regret, game.rows() * w}, {v.state.regret, game.rows() * w});
    Coverage coverage;
    std::size_t fallbacks = 0;
    std::vector<double> before(game.rows() * w);
    for (std::int64_t t = 1; t <= rounds; ++t) {
        propose(a.view(), c.view(), game.counts(), seed, t);
        control.round(a.view(), schedule, t, t);
        std::copy_n(v.state.regret, before.size(), before.data());
        round_retained(retained, v, schedule, t, t);
        coverage.observe(before, v, game.counts());
        compare_state(a.view(), v, label);
        const auto fa = zero_mass_rows(a.view().regret, false, a.view().innovation, game.counts(), w, schedule, t);
        const auto fc = zero_mass_rows(v.state.regret, true, v.state.innovation, game.counts(), w, schedule, t);
        CHECK(fa == fc);
        fallbacks += fc;
    }
    std::printf("%-34.*s nu=%-3g start %-7s %4d rounds: EXACT  drops %zu resets %zu carried %zu min %.3g"
                " zero-mass rows %zu\n",
                static_cast<int>(label.size()), label.data(), nu, start_name(seed), rounds,
                coverage.drops, coverage.resets, coverage.carried, coverage.most_negative, fallbacks);
    if (seed) CHECK(coverage.drops > 0);  // the retained branches are exercised
}


// R-PDCFR+ (b-pdcfr+ / bh-pdcfr+): one guarded round at a time, comparing after every round the
// state, the budget (account bitwise, clocks, per-rule acceptance counts, mode) and the work
// counters (attempts per rule, interventions, candidate rows).
template <class Backend>
void guarded(Backend& control, Backend& retained, bool half_first, double nu, int rounds, std::uint64_t seed,
             std::string_view label) {
    const auto& game = control.game();
    const auto w = static_cast<std::size_t>(game.width());
    auto a = StrategicTable::uniform(game.counts(), w), c = StrategicTable::uniform(game.counts(), w);
    start(a.view(), c.view(), game.counts(), seed);
    const RetainedView v{c.view(), {nu}};
    PredictionBudget ba, bc;
    PredictionScratch sa;
    RetainedPredictionScratch sc;
    PredictionWork wa, wc;
    Coverage coverage;
    std::vector<double> before(game.rows() * w);
    for (int t = 1; t <= rounds; ++t) {
        propose(a.view(), c.view(), game.counts(), seed, t);
        advance_safeguarded(control, a.view(), 1, half_first, ba, sa, &wa);
        std::copy_n(v.state.regret, before.size(), before.data());
        advance_safeguarded_retained(retained, v, 1, half_first, bc, sc, &wc);
        coverage.observe(before, v, game.counts());
        compare_state(a.view(), v, label);
        CHECK(std::memcmp(&ba.account, &bc.account, sizeof(double)) == 0);
        CHECK(ba.regret_clock == bc.regret_clock && ba.average_clock == bc.average_clock && ba.regret_clock == t);
        CHECK(ba.accepted == bc.accepted && ba.mode == bc.mode);
        CHECK(wa.attempts == wc.attempts && wa.interventions == wc.interventions);
        CHECK(wa.candidate_reach_rows == wc.candidate_reach_rows &&
              wa.candidate_policy_rows == wc.candidate_policy_rows && wa.strategic_rows == wc.strategic_rows);
    }
    std::printf("%-34.*s nu=%-3g start %-7s %4d rounds: EXACT  drops %zu resets %zu carried %zu min %.3g"
                " accepted %llu/%llu/%llu interventions %llu\n",
                static_cast<int>(label.size()), label.data(), nu, start_name(seed), rounds,
                coverage.drops, coverage.resets, coverage.carried, coverage.most_negative,
                static_cast<unsigned long long>(bc.accepted[0]), static_cast<unsigned long long>(bc.accepted[1]),
                static_cast<unsigned long long>(bc.accepted[2]), static_cast<unsigned long long>(wc.interventions));
    if (seed) CHECK(coverage.drops > 0);
    guard_rounds += rounds;
    guard_interventions += wc.interventions;
    guard_monotone += bc.accepted[2];
}

// Transactional rollback (cf. C5 F103, without pruning). Three runs: the control A, the retained
// run C that every third round snapshots, speculates one round on a perturbed proposal, rejects it
// and restores, and the retained run C' that never speculates. After every committed round C must
// equal C' bitwise (signed regret and budget included) and A in the positive part.
template <class Backend>
void rollback(Backend& control, Backend& retained, Backend& plain, bool guard, bool half_first, bool cfr_plus,
              double nu, int rounds, std::string_view label) {
    const auto& game = control.game();
    const auto w = static_cast<std::size_t>(game.width());
    const std::size_t n = game.rows() * w;
    auto a = StrategicTable::uniform(game.counts(), w), c = StrategicTable::uniform(game.counts(), w),
         d = StrategicTable::uniform(game.counts(), w);
    const RetainedView v{c.view(), {nu}}, u{d.view(), {nu}};
    PredictionBudget ba, bc, bd;
    PredictionScratch sa;
    RetainedPredictionScratch sc, sd;
    RetainedSnapshot snapshot;
    const auto full = PredictiveDcfrPlus{2.3, 0., 5};
    const auto half = HalfPredictiveDcfrPlus{2.3, 0., 5};
    const auto plus = CfrPlus{0., 0., 1};
    auto step_retained = [&](Backend& backend, const RetainedView& x, PredictionBudget& b, RetainedPredictionScratch& sx) {
        if (guard) {
            advance_safeguarded_retained(backend, x, 1, half_first, b, sx);
        } else {
            const auto t = b.regret_clock + 1;
            if (cfr_plus) round_retained(backend, x, plus, t, t);
            else if (half_first) round_retained(backend, x, half, t, t);
            else round_retained(backend, x, full, t, t);
            b.regret_clock = b.average_clock = t;
        }
    };
    std::size_t rejected = 0, changed_negatives = 0;
    for (int t = 1; t <= rounds; ++t) {
        if (t % 3 == 0) {
            snapshot.capture(v, bc);
            const std::vector<double> committed(v.state.regret, v.state.regret + n);
            const auto p = random_policy(game.counts(), w, 5000 + static_cast<std::uint64_t>(t));
            std::copy(p.begin(), p.end(), v.state.current);
            step_retained(retained, v, bc, sc);
            for (std::size_t k = 0; k < n; ++k)
                changed_negatives += (committed[k] < 0. || v.state.regret[k] < 0.) && committed[k] != v.state.regret[k];
            snapshot.restore(v, bc);
            ++rejected;
        }
        if (guard) {
            advance_safeguarded(control, a.view(), 1, half_first, ba, sa);
        } else {
            if (cfr_plus) control.round(a.view(), plus, t, t);
            else if (half_first) control.round(a.view(), half, t, t);
            else control.round(a.view(), full, t, t);
            ba.regret_clock = ba.average_clock = t;
        }
        step_retained(retained, v, bc, sc);
        step_retained(plain, u, bd, sd);
        same(u.state.current, v.state.current, 4 * n, "committed state", label);  // all four arrays, signed regret
        CHECK(std::memcmp(&bc.account, &bd.account, sizeof(double)) == 0 && bc.regret_clock == bd.regret_clock &&
              bc.average_clock == bd.average_clock && bc.accepted == bd.accepted && bc.mode == bd.mode);
        compare_state(a.view(), v, label);
        CHECK(std::memcmp(&ba.account, &bc.account, sizeof(double)) == 0 && ba.accepted == bc.accepted &&
              ba.regret_clock == bc.regret_clock);
    }
    std::printf("%-34.*s nu=%-3g %4d rounds: EXACT  %zu speculative rounds rejected, %zu retained"
                " coordinates touched and restored, snapshot %zu bytes\n",
                static_cast<int>(label.size()), label.data(), nu, rounds, rejected, changed_negatives,
                snapshot.bytes());
    CHECK(changed_negatives > 0);
}

template <class R>
void native_game(const R& rules, std::string_view name, int rounds) {
    ImplicitGame<R> game(rules);
    auto run = [&](auto& control, auto& retained, std::string_view topology) {
        for (const std::uint64_t seed : {std::uint64_t{0}, std::uint64_t{7}, proposing})
            for (const double nu : {1., .5}) {
                for (const char* schedule : {"cfr+", "dcfr+", "pdcfr+", "h-pdcfr+"}) {
                    const std::string label = std::string(name) + " " + std::string(topology) + " " + schedule;
                    std::visit(
                        [&](const auto& s) {
                            if constexpr (Retainable<std::decay_t<decltype(s)>::kind>)
                                unguarded(control, retained, s, nu, rounds, seed, label);
                        },
                        schedule_named(schedule));
                }
                for (const bool half_first : {false, true}) {
                    const std::string label = std::string(name) + " " + std::string(topology) +
                                              (half_first ? " bh-pdcfr+" : " b-pdcfr+");
                    guarded(control, retained, half_first, nu, rounds, seed, label);
                }
            }
    };
    auto transactions = [&](auto& control, auto& retained, auto& plain, std::string_view topology) {
        const int count = std::min(rounds, 120);
        for (const double nu : {1., .5}) {
            rollback(control, retained, plain, false, false, true, nu, count,
                     std::string(name) + " " + std::string(topology) + " cfr+ rollback");
            for (const bool guard : {false, true})
                for (const bool half_first : {false, true}) {
                    const char* schedule = guard ? (half_first ? "bh-pdcfr+" : "b-pdcfr+")
                                                 : (half_first ? "h-pdcfr+" : "pdcfr+");
                    const std::string label = std::string(name) + " " + std::string(topology) + " " + schedule +
                                              " rollback";
                    rollback(control, retained, plain, guard, half_first, false, nu, count, label);
                }
        }
    };
    if (name == "ld6") {
        Procedural<R> control(game), retained(game), plain(game);
        run(control, retained, "procedural");
        transactions(control, retained, plain, "procedural");
    } else {
        Materialized<R> control(game), retained(game), plain(game);
        run(control, retained, "materialized");
        transactions(control, retained, plain, "materialized");
    }
}

// A synthetic Mia turn with nontrivial continuations (the full Mia DAG is checked in Python).
void mia_turn(int mode, double nu, int rounds) {
    namespace m = negamix::mia;
    const std::size_t throws = 3, claims = 6, first = m::types - claims;
    std::array<double, m::types> chance{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 2};
    for (double& probability : chance) probability /= 36.;
    std::vector<double> contest(m::types * claims), continuation(throws * claims);
    for (std::size_t t = 0; t < m::types; ++t)
        for (std::size_t k = 0; k < claims; ++k)
            contest[t * claims + k] = (t >= first + k ? 1. : -1.) * (k + 1 == claims ? 1. : .5);
    for (std::size_t j = 0; j < throws; ++j)
        for (std::size_t k = 0; k + 1 < claims; ++k)
            continuation[j * claims + k] = .37 - .11 * static_cast<double>(k) + .05 * static_cast<double>(j);
    const m::Turn turn{throws, claims, contest, continuation, chance};
    auto initial = [&] {
        std::array<std::vector<double>, 6> s;
        s[0].assign(turn.roller_size(), 0.);
        s[1].assign(turn.receiver_size(), 0.);
        for (std::size_t j = 0; j < throws; ++j)
            for (std::size_t t = 0; t < m::types; ++t)
                for (std::size_t a = 0; a < m::legal(turn, true, j * m::types + t); ++a)
                    s[0][turn.x(j, t, a)] = 1. / static_cast<double>(m::legal(turn, true, j * m::types + t));
        for (std::size_t r = 0; r < throws * claims; ++r) {
            const auto n = m::legal(turn, false, r);
            s[1][2 * r] = n == 1 ? 1. : .5;
            s[1][2 * r + 1] = n == 1 ? 0. : .5;
        }
        for (std::size_t k = 2; k < 6; ++k) s[k].assign(s[k % 2].size(), 0.);
        return s;
    };
    auto a = initial(), c = initial();
    auto spans = [](std::array<std::vector<double>, 6>& s) {
        std::array<std::span<double>, 6> out;
        for (std::size_t k = 0; k < 6; ++k) out[k] = s[k];
        return out;
    };
    m::Ledger la, lc;
    std::size_t drops = 0, resets = 0;
    const std::string where = "mia-turn mode " + std::to_string(mode);
    for (std::int64_t t = 0; t < rounds; ++t) {
        const auto before = c;
        la = m::advance(turn, spans(a), t, t + 1, mode, la);
        lc = m::advance_retained(turn, spans(c), t, t + 1, mode, lc, {nu});
        for (std::size_t k = 0; k < 6; ++k) {
            const std::size_t n = a[k].size();
            if (k == 2 || k == 3) {
                std::vector<double> clipped(n);
                clipped_from_retained(c[k], clipped);
                same(a[k].data(), clipped.data(), n, "positive regret", where);
                for (std::size_t i = 0; i < n; ++i) {
                    drops += before[k][i] >= 0. && c[k][i] < 0.;
                    resets += before[k][i] < 0. && c[k][i] > 0.;
                }
            } else {
                same(a[k].data(), c[k].data(), n, k < 2 ? "policy" : "average", where);
            }
        }
        CHECK(std::memcmp(&la.account, &lc.account, sizeof(double)) == 0);
        CHECK(la.choices == lc.choices && la.clamps == lc.clamps);
        CHECK(std::memcmp(&la.max_deficit, &lc.max_deficit, sizeof(double)) == 0);
    }
    std::printf("%-34s nu=%-3g %4d rounds: EXACT  drops %zu resets %zu choices %llu/%llu/%llu\n", where.c_str(), nu,
                rounds, drops, resets, static_cast<unsigned long long>(lc.choices[0]),
                static_cast<unsigned long long>(lc.choices[1]), static_cast<unsigned long long>(lc.choices[2]));
    CHECK(drops > 0);
}

void theorem_step() {
    // C5 Theorem 1 on a hand-checked sequence, d = 1: R~ = -20, then g = -1, 2, -1.
    CHECK(retain(-20., -1., 1., 1.) == -21.);
    CHECK(retain(-21., 2., 1., 1.) == 2.);   // Brown's reset: the clipped run also has Q = 2
    CHECK(retain(2., -1., 1., 1.) == 1.);
    CHECK(retain(-20., -1., 1., .5) == -11.);  // discounted retention
    CHECK(!std::signbit(positive_part(-0.)) && positive_part(-3.) == 0. && positive_part(2.5) == 2.5);
    // Conversions: A -> C is the identity on clipped arrays and rejects negatives; C -> A clips.
    std::array<double, 3> q{0., 1., 2.}, r{};
    retained_from_clipped(q, r);
    CHECK(r == q);
    std::array<double, 3> bad{0., -1., 2.};
    bool rejected = false;
    try {
        retained_from_clipped(bad, r);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    CHECK(rejected);
    clipped_from_retained(bad, r);
    CHECK(r == (std::array<double, 3>{0., 0., 2.}));
}

}  // namespace

int main() {
    const char* ld6_env = std::getenv("RETAINED_LD6_ROUNDS");
    const int ld6_rounds = ld6_env ? std::atoi(ld6_env) : 32;
    const char* only = std::getenv("RETAINED_ONLY");  // one native game (and no Mia turn)
    theorem_step();
    for (std::string_view name : game_names) {
        if (only && name != only) continue;
        const int rounds = name == "ld6" ? ld6_rounds : (name == "leduc" || name == "kuhn13" ? 300 : 600);
        std::visit([&](const auto& rules) { native_game(rules, name, rounds); }, rules_named(name));
    }
    for (int mode = 0; mode < 6 && !only; ++mode)
        for (const double nu : {1., .5}) mia_turn(mode, nu, 600);
    std::printf("guarded rounds %llu, interventions %llu, monotone fallbacks %llu\n",
                static_cast<unsigned long long>(guard_rounds), static_cast<unsigned long long>(guard_interventions),
                static_cast<unsigned long long>(guard_monotone));
    if (!only) CHECK(guard_interventions > 0);  // the guard's alternative and fallback paths are exercised
    std::printf("sign-of-zero differences: %zu\n", signed_zero_cases);
    return 0;
}
