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

void compare_state(StrategyView a, const RetainedView& c, std::string_view where) {
    const std::size_t n = a.rows * a.width;
    std::vector<double> clipped(n);
    clipped_from_retained({c.state.regret, n}, clipped);
    same(a.current, c.state.current, n, "policy", where);
    same(a.regret, clipped.data(), n, "positive regret", where);
    same(a.average, c.state.average, n, "average", where);
    same(a.innovation, c.state.innovation, n, "innovation", where);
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
    std::vector<double> before(game.rows() * w);
    for (std::int64_t t = 1; t <= rounds; ++t) {
        control.round(a.view(), schedule, t, t);
        std::copy_n(v.state.regret, before.size(), before.data());
        round_retained(retained, v, schedule, t, t);
        coverage.observe(before, v, game.counts());
        compare_state(a.view(), v, label);
    }
    std::printf("%-34.*s nu=%-3g start %-7s %4d rounds: EXACT  drops %zu resets %zu carried %zu min %.3g\n",
                static_cast<int>(label.size()), label.data(), nu, seed ? "random" : "uniform", rounds,
                coverage.drops, coverage.resets, coverage.carried, coverage.most_negative);
    if (seed) CHECK(coverage.drops > 0);  // the retained branches are exercised
}

template <class R>
void native_game(const R& rules, std::string_view name, int rounds) {
    ImplicitGame<R> game(rules);
    auto run = [&](auto& control, auto& retained, std::string_view topology) {
        for (const std::uint64_t seed : {0, 7})
            for (const double nu : {1., .5}) {
                const std::string label = std::string(name) + " " + std::string(topology) + " cfr+";
                unguarded(control, retained, CfrPlus{0., 0., 1}, nu, rounds, seed, label);
            }
    };
    if (name == "ld6") {
        Procedural<R> control(game), retained(game);
        run(control, retained, "procedural");
    } else {
        Materialized<R> control(game), retained(game);
        run(control, retained, "materialized");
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
    theorem_step();
    for (std::string_view name : game_names) {
        const int rounds = name == "ld6" ? 12 : (name == "leduc" || name == "kuhn13" ? 300 : 600);
        std::visit([&](const auto& rules) { native_game(rules, name, rounds); }, rules_named(name));
    }
    for (const double nu : {1., .5}) mia_turn(0, nu, 600);
    std::printf("sign-of-zero differences: %zu\n", signed_zero_cases);
    return 0;
}
