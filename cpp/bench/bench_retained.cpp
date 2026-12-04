// SPDX-License-Identifier: BSL-1.0
// S10d'.1 overhead of the retained-regret representation with pruning disabled.
//
//   negamix_bench_retained [repeats] [target_seconds_per_block]
//
// For each game and optimizer, the control (A) and the retained (C, nu = 1) runs are first warmed
// up for the same number of rounds from the uniform start (so C carries its negative history).
// Each timed block copies the warm state into a working table (untimed) and advances N rounds.
// Blocks run in ABBA order (A C C A, then C A A C, ...), `repeats` times per path. Reported: the
// median and range of ns per round for A and C, and the median of the per-repeat ratios C/A.
//
// Two scopes: `round` (traversal + update, what an iteration costs) and `update` (apply_seat
// alone on fixed feedback, the only code that differs). Prints one JSON object per line.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "negamix/negamix.hpp"
#include "negamix/retained_mia.hpp"
#include "negamix/retained_optimizer.hpp"
#include "negamix/safeguarded_optimizer.hpp"

using namespace negamix;
using Clock = std::chrono::steady_clock;

namespace {

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : .5 * (v[n / 2 - 1] + v[n / 2]);
}

struct Result {
    std::vector<double> a, c, ratio;
};

// ABBA-interleaved timing of two block functions (each returns elapsed seconds for `n` units).
Result abba(const std::function<double(std::int64_t)>& block_a, const std::function<double(std::int64_t)>& block_c,
            std::int64_t n, int repeats) {
    Result r;
    for (int k = 0; k < repeats; ++k) {
        double ta, tc;
        if (k % 2 == 0) {
            const double a1 = block_a(n), c1 = block_c(n), c2 = block_c(n), a2 = block_a(n);
            ta = .5 * (a1 + a2);
            tc = .5 * (c1 + c2);
        } else {
            const double c1 = block_c(n), a1 = block_a(n), a2 = block_a(n), c2 = block_c(n);
            ta = .5 * (a1 + a2);
            tc = .5 * (c1 + c2);
        }
        r.a.push_back(1e9 * ta / static_cast<double>(n));
        r.c.push_back(1e9 * tc / static_cast<double>(n));
        r.ratio.push_back(tc / ta);
    }
    return r;
}

void report(std::string_view game, std::string_view schedule, std::string_view scope, std::int64_t n,
            const Result& r, std::size_t rows, std::size_t width) {
    auto [amin, amax] = std::minmax_element(r.a.begin(), r.a.end());
    auto [cmin, cmax] = std::minmax_element(r.c.begin(), r.c.end());
    auto [rmin, rmax] = std::minmax_element(r.ratio.begin(), r.ratio.end());
    std::printf("{\"game\":\"%.*s\",\"schedule\":\"%.*s\",\"scope\":\"%.*s\",\"units_per_block\":%lld,"
                "\"repeats\":%zu,\"rows\":%zu,\"width\":%zu,"
                "\"control_ns\":{\"median\":%.1f,\"min\":%.1f,\"max\":%.1f},"
                "\"retained_ns\":{\"median\":%.1f,\"min\":%.1f,\"max\":%.1f},"
                "\"ratio\":{\"median\":%.4f,\"min\":%.4f,\"max\":%.4f}}\n",
                static_cast<int>(game.size()), game.data(), static_cast<int>(schedule.size()), schedule.data(),
                static_cast<int>(scope.size()), scope.data(), static_cast<long long>(n), r.a.size(), rows, width,
                median(r.a), *amin, *amax, median(r.c), *cmin, *cmax, median(r.ratio), *rmin, *rmax);
    std::fflush(stdout);
}

// Units per block so that one block lasts about `target` seconds.
std::int64_t calibrate(const std::function<double(std::int64_t)>& block, double target) {
    std::int64_t n = 1;
    for (;;) {
        const double t = block(n);
        if (t >= target / 4. || n >= (std::int64_t{1} << 30)) return std::max<std::int64_t>(1, static_cast<std::int64_t>(static_cast<double>(n) * target / std::max(t, 1e-9)));
        n *= 4;
    }
}

template <class Backend, class Make>
void game(std::string_view name, Make make, int repeats, double target) {
    using Table = StrategicTable;
    Backend backend_a = make(), backend_c = make();
    const auto& g = backend_a.game();
    const auto w = static_cast<std::size_t>(g.width());
    const std::size_t n = g.rows() * w;
    const std::int64_t warm = name == "ld6" ? 8 : 64;
    for (const char* schedule : {"cfr+", "pdcfr+", "b-pdcfr+"}) {
        const bool guarded = std::string_view(schedule) == "b-pdcfr+";
        auto a = Table::uniform(g.counts(), w), c = Table::uniform(g.counts(), w);
        const RetainedView cv{c.view(), {1.}};
        PredictionBudget ba, bc;
        PredictionScratch sa;
        RetainedPredictionScratch sc;
        const auto plus = CfrPlus{0., 0., 1};
        const auto full = PredictiveDcfrPlus{2.3, 0., 5};
        auto run_a = [&](StrategyView s, PredictionBudget& b, std::int64_t from, std::int64_t rounds) {
            if (guarded) advance_safeguarded(backend_a, s, rounds, false, b, sa);
            else if (schedule[0] == 'c') backend_a.advance(s, plus, from, from + rounds);
            else backend_a.advance(s, full, from, from + rounds);
        };
        auto run_c = [&](const RetainedView& v, PredictionBudget& b, std::int64_t from, std::int64_t rounds) {
            if (guarded) advance_safeguarded_retained(backend_c, v, rounds, false, b, sc);
            else if (schedule[0] == 'c') advance_retained(backend_c, v, plus, from, from + rounds);
            else advance_retained(backend_c, v, full, from, from + rounds);
        };
        run_a(a.view(), ba, 0, warm);
        run_c(cv, bc, 0, warm);
        const auto census_c = census(cv, g.counts());
        // Working copies, refilled from the warm state before each block (untimed).
        auto wa = Table::uniform(g.counts(), w), wc = Table::uniform(g.counts(), w);
        const RetainedView wcv{wc.view(), {1.}};
        PredictionBudget pa, pc;
        auto block_a = [&](std::int64_t rounds) {
            std::copy_n(a.view().current, 4 * n, wa.view().current);
            pa = ba;
            const auto t0 = Clock::now();
            run_a(wa.view(), pa, warm, rounds);
            return std::chrono::duration<double>(Clock::now() - t0).count();
        };
        auto block_c = [&](std::int64_t rounds) {
            std::copy_n(c.view().current, 4 * n, wc.view().current);
            pc = bc;
            const auto t0 = Clock::now();
            run_c(wcv, pc, warm, rounds);
            return std::chrono::duration<double>(Clock::now() - t0).count();
        };
        const std::int64_t rounds = calibrate(block_a, target);
        report(name, schedule, "round", rounds, abba(block_a, block_c, rounds, repeats), g.rows(), w);
        if (guarded) continue;
        // Update only: both seats' apply_seat on the feedback of the warm policy.
        std::vector<double> q[2], weighted[2];
        for (int seat = 0; seat < 2; ++seat) {
            seat_feedback(backend_a, a.view().current, seat);
            q[seat] = backend_a.workspace().q;
            weighted[seat] = backend_a.workspace().weighted;
        }
        auto update_a = [&](std::int64_t reps) {
            std::copy_n(a.view().current, 4 * n, wa.view().current);
            const auto t0 = Clock::now();
            for (std::int64_t k = 0; k < reps; ++k)
                for (int seat = 0; seat < 2; ++seat) {
                    const auto t = warm + 1 + k;
                    if (schedule[0] == 'c') apply_seat(wa.view(), q[seat].data(), weighted[seat].data(), g.counts(), g.seats(), seat, plus, t, t);
                    else apply_seat(wa.view(), q[seat].data(), weighted[seat].data(), g.counts(), g.seats(), seat, full, t, t);
                }
            return std::chrono::duration<double>(Clock::now() - t0).count();
        };
        auto update_c = [&](std::int64_t reps) {
            std::copy_n(c.view().current, 4 * n, wc.view().current);
            const auto t0 = Clock::now();
            for (std::int64_t k = 0; k < reps; ++k)
                for (int seat = 0; seat < 2; ++seat) {
                    const auto t = warm + 1 + k;
                    if (schedule[0] == 'c') apply_seat_retained(wcv, q[seat].data(), weighted[seat].data(), g.counts(), g.seats(), seat, plus, t, t);
                    else apply_seat_retained(wcv, q[seat].data(), weighted[seat].data(), g.counts(), g.seats(), seat, full, t, t);
                }
            return std::chrono::duration<double>(Clock::now() - t0).count();
        };
        const std::int64_t reps = calibrate(update_a, target);
        report(name, schedule, "update", reps, abba(update_a, update_c, reps, repeats), g.rows(), w);
        std::printf("{\"game\":\"%.*s\",\"schedule\":\"%s\",\"scope\":\"census\",\"warm_rounds\":%lld,"
                    "\"legal_coordinates_negative\":%zu,\"most_negative\":%.6g}\n",
                    static_cast<int>(name.size()), name.data(), schedule, static_cast<long long>(warm),
                    census_c.negative, census_c.most_negative);
    }
}

void mia_bench(int repeats, double target) {
    namespace m = negamix::mia;
    const std::size_t throws = 3, claims = 20, first = m::types - claims;
    std::array<double, m::types> chance{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 2};
    for (double& probability : chance) probability /= 36.;
    std::vector<double> contest(m::types * claims), continuation(throws * claims);
    for (std::size_t t = 0; t < m::types; ++t)
        for (std::size_t k = 0; k < claims; ++k)
            contest[t * claims + k] = (t >= first + k ? 1. : -1.) * (k + 1 == claims ? 1. : .5);
    for (std::size_t j = 0; j < throws; ++j)
        for (std::size_t k = 0; k + 1 < claims; ++k)
            continuation[j * claims + k] = .37 - .02 * static_cast<double>(k) + .05 * static_cast<double>(j);
    const m::Turn turn{throws, claims, contest, continuation, chance};
    for (const int mode : {0, 2, 4}) {
        std::array<std::vector<double>, 6> a, c, wa, wc;
        a[0].assign(turn.roller_size(), 0.);
        a[1].assign(turn.receiver_size(), 0.);
        for (std::size_t j = 0; j < throws; ++j)
            for (std::size_t t = 0; t < m::types; ++t) {
                const auto count = m::legal(turn, true, j * m::types + t);
                for (std::size_t x = 0; x < count; ++x) a[0][turn.x(j, t, x)] = 1. / static_cast<double>(count);
            }
        for (std::size_t r = 0; r < throws * claims; ++r) {
            const auto count = m::legal(turn, false, r);
            a[1][2 * r] = count == 1 ? 1. : .5;
            a[1][2 * r + 1] = count == 1 ? 0. : .5;
        }
        for (std::size_t k = 2; k < 6; ++k) a[k].assign(a[k % 2].size(), 0.);
        c = a;
        auto spans = [](std::array<std::vector<double>, 6>& s) {
            std::array<std::span<double>, 6> out;
            for (std::size_t k = 0; k < 6; ++k) out[k] = s[k];
            return out;
        };
        const std::int64_t warm = 64;
        const auto la = m::advance(turn, spans(a), 0, warm, mode, {});
        const auto lc = m::advance_retained(turn, spans(c), 0, warm, mode, {}, {1.});
        auto block_a = [&](std::int64_t rounds) {
            wa = a;
            const auto t0 = Clock::now();
            m::advance(turn, spans(wa), warm, warm + rounds, mode, la);
            return std::chrono::duration<double>(Clock::now() - t0).count();
        };
        auto block_c = [&](std::int64_t rounds) {
            wc = c;
            const auto t0 = Clock::now();
            m::advance_retained(turn, spans(wc), warm, warm + rounds, mode, lc, {1.});
            return std::chrono::duration<double>(Clock::now() - t0).count();
        };
        const std::int64_t rounds = calibrate(block_a, target);
        const char* names[] = {"cfr+", "dcfr+", "pdcfr+", "h", "b", "bh"};
        report("mia-turn-3x20", names[mode], "round", rounds, abba(block_a, block_c, rounds, repeats),
               turn.roller_size() / (claims + 1), claims + 1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const int repeats = argc > 1 ? std::atoi(argv[1]) : 7;
    const double target = argc > 2 ? std::atof(argv[2]) : .2;
    const char* only = std::getenv("RETAINED_ONLY");
    for (std::string_view name : game_names) {
        if (only && name != only) continue;
        std::visit(
            [&](const auto& rules) {
                using R = std::decay_t<decltype(rules)>;
                static std::optional<ImplicitGame<R>> holder;
                holder.emplace(rules);
                if (name == "ld6")
                    game<Procedural<R>>(name, [&] { return Procedural<R>(*holder); }, repeats, target);
                else
                    game<Materialized<R>>(name, [&] { return Materialized<R>(*holder); }, repeats, target);
            },
            rules_named(name));
    }
    if (!only || std::string_view(only) == "mia") mia_bench(repeats, target);
    return 0;
}
