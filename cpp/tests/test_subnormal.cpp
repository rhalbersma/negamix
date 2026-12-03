// SPDX-License-Identifier: BSL-1.0
// Engine 0.1.1: exact rescaling of tiny and subnormal range maxima in ContinuationSolver::set_ranges.
//
// In engine 0.1.0 (78c19ed) a positive range maximum top < 1 / DBL_MAX (about 5.56e-309, subnormal) made 1 / top
// overflow to inf: the rival's masses became inf/NaN and the gap NaN, so a reached state looked unreached. Here:
//   * scale invariance: ranges {top, 0, top, ...} against {1, 0, 1, ...} for every positive top (ordinary, DBL_MIN,
//     1e-300, just above and just below 1 / DBL_MAX, 1e-310, 1e-320, the smallest subnormal): bitwise wherever the
//     rescaling is exact (the 0.1.1 division path below 1 / DBL_MAX, powers of two), else to a relative 1e-12;
//   * general subnormal ranges: equal to the same ranges scaled into the normal range by an exact power of two, to a
//     relative 1e-12 (division and reciprocal multiplication may differ in the last ulp);
//   * zero versus positive subnormal, both directions: an all-zero range is unreached (NaN gap, zero rival masses and
//     values); a positive subnormal range is reached (finite gap, rival masses as for an ordinary range);
//   * FTZ/DAZ (x86 MXCSR, all compilers): under denormals-are-zero a subnormal range reads as zero and follows the
//     zero-range convention (the documented behaviour); normal ranges are unaffected;
//   * engine version: negamix::engine_version equals the CMake package version.
// Kuhn (d1) and Leduc (d2), every boundary state, deterministic policies.
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <xmmintrin.h>
#define NEGAMIX_TEST_MXCSR 1
#endif

#include "check.hpp"
#include "negamix/negamix.hpp"
#include "negamix/search/search.hpp"

using namespace negamix;
using namespace negamix::search;

namespace {

struct Result {
    double gap;
    std::vector<double> values[2], mass[2];
};

template <GameRules R>
Result evaluate(const Forest<R>& prefix, std::size_t b, const std::vector<double>& x0, const std::vector<double>& x1) {
    ContinuationSolver<R, false> solver(prefix, b);
    solver.set_oracle(false);
    const auto& f = solver.forest();
    const auto p = random_policy(f.counts(), static_cast<std::size_t>(f.width()), 0x5eed + b);
    Work work;
    Result r;
    r.gap = solver.candidate(p.data(), x0.data(), x1.data(), work);
    for (int s = 0; s < 2; ++s) {
        r.values[s] = solver.values(s);
        r.mass[s] = solver.mass(s);
    }
    return r;
}

bool same(const Result& a, const Result& b) {
    const bool gaps = (std::isnan(a.gap) && std::isnan(b.gap)) || bitwise_equal(&a.gap, &b.gap, 1);
    for (int s = 0; s < 2; ++s)
        if (!bitwise_equal(a.values[s], b.values[s]) || !bitwise_equal(a.mass[s], b.mass[s])) return false;
    return gaps;
}

bool close(double a, double b) { return std::abs(a - b) <= 1e-12 * std::max(1., std::abs(b)); }

bool close(const Result& a, const Result& b) {
    if (!close(a.gap, b.gap)) return false;
    for (int s = 0; s < 2; ++s)
        for (std::size_t t = 0; t < a.values[s].size(); ++t)
            if (!close(a.values[s][t], b.values[s][t]) || !close(a.mass[s][t], b.mass[s][t])) return false;
    return true;
}

bool unreached(const Result& r, int rival) {
    if (!std::isnan(r.gap)) return false;
    for (std::size_t t = 0; t < r.mass[rival].size(); ++t)
        if (r.mass[rival][t] != 0. || r.values[rival][t] != 0.) return false;
    return true;
}

const double tops[] = {1., 0.37, DBL_MIN, 1e-300, 5.6e-309, 5.5e-309, 1e-310, 1e-320,
                       std::numeric_limits<double>::denorm_min()};

std::vector<double> pattern(std::size_t n, double top) {  // {top, 0, top, 0, ...}, never all zero
    std::vector<double> x(n, 0.);
    for (std::size_t t = 0; t < n; t += 2) x[t] = top;
    return x;
}

std::vector<double> ordinary(std::size_t n, double shift) {
    std::vector<double> x(n);
    for (std::size_t t = 0; t < n; ++t) x[t] = 0.25 + 0.5 * std::fmod(shift + 0.37 * static_cast<double>(t), 1.);
    return x;
}

template <GameRules R>
int run(const char* name, R rules, int depth, bool daz) {
    ImplicitGame<R> game(std::move(rules));
    const auto prefix = Forest<R>::prefix(game, balanced_horizon(game, depth));
    int checked = 0;
    for (std::size_t b = 0; b < prefix.boundary().size(); ++b) {
        const auto& st = prefix.boundary()[b];
        const auto n0 = static_cast<std::size_t>(st.types[0]), n1 = static_cast<std::size_t>(st.types[1]);
        const auto x1 = ordinary(n1, 0.1);
        const Result reference = evaluate(prefix, b, pattern(n0, 1.), x1);
        for (const double top : tops) {
            const bool subnormal = top < DBL_MIN;
            // exact rescaling to {1, 0, 1, ...}: the 0.1.1 division path (1 / top overflows) and powers of two;
            // otherwise the 0.1.0 reciprocal path may round x * (1 / top) to 1 - ulp, so compare to 1e-12
            int e = 0;
            const bool exact = !std::isfinite(1. / top) || std::frexp(top, &e) == 0.5;
            auto agree = [&](const Result& u, const Result& v) { return exact ? same(u, v) : close(u, v); };
            // seat 0 at {top, 0, top, ...}: rescaled exactly to {1, 0, 1, ...}
            const Result r = evaluate(prefix, b, pattern(n0, top), x1);
            if (daz && subnormal) CHECK(unreached(r, 1));
            else CHECK(agree(r, reference));
            // seat 1 tiny, seat 0 ordinary: the same with the roles exchanged
            const auto x0 = ordinary(n0, 0.3);
            const Result r1 = evaluate(prefix, b, x0, pattern(n1, top));
            if (daz && subnormal) CHECK(unreached(r1, 0));
            else CHECK(agree(r1, evaluate(prefix, b, x0, pattern(n1, 1.))));
            // general ranges below the maximum: against the ranges scaled into the normal range by 2^k (exact)
            if (!daz && top < 1.) {
                const int k = 1074;  // 2^1074 * denorm_min = 1: every positive double scaled stays finite
                auto tiny = ordinary(n0, 0.7);
                double m = 0.;
                for (auto v : tiny) m = std::max(m, v);
                std::vector<double> small(n0), scaled(n0);
                for (std::size_t t = 0; t < n0; ++t) {
                    small[t] = tiny[t] / m * top;  // maximum exactly top
                    scaled[t] = std::ldexp(small[t], std::min(k, std::max(0, -std::ilogb(top))));
                }
                CHECK(close(evaluate(prefix, b, small, x1), evaluate(prefix, b, scaled, x1)));
            }
            ++checked;
        }
        // zero versus positive subnormal, both directions: zero is unreached, a positive subnormal is reached
        const std::vector<double> zero0(n0, 0.), zero1(n1, 0.);
        CHECK(unreached(evaluate(prefix, b, zero0, x1), 1));
        CHECK(unreached(evaluate(prefix, b, ordinary(n0, 0.2), zero1), 0));
        const double sub = 1e-315;
        const Result both = evaluate(prefix, b, pattern(n0, sub), pattern(n1, sub));
        if (daz) CHECK(unreached(both, 0) && unreached(both, 1));
        else CHECK(same(both, evaluate(prefix, b, pattern(n0, 1.), pattern(n1, 1.))) && std::isfinite(both.gap));
        CHECK(unreached(evaluate(prefix, b, zero0, pattern(n1, sub)), 1));
        CHECK(unreached(evaluate(prefix, b, pattern(n0, sub), zero1), 0));
    }
    std::printf("%-6s d%d %s: %zu boundary states, %d range maxima each, zero/subnormal distinction\n", name, depth,
                daz ? "FTZ+DAZ" : "default", prefix.boundary().size(), checked / static_cast<int>(prefix.boundary().size()));
    return checked;
}

}  // namespace

int main() {
    CHECK(std::string_view(engine_version) == std::string_view(NEGAMIX_PROJECT_VERSION));
    CHECK(std::isinf(1. / 5.5e-309) && std::isfinite(1. / 5.6e-309));  // the thresholds the cases straddle
    run("kuhn", games::Kuhn(3), 1, false);
    run("leduc", games::Leduc(), 2, false);
#ifdef NEGAMIX_TEST_MXCSR
    const unsigned saved = _mm_getcsr();
    _mm_setcsr(saved | 0x8040u);  // FTZ (bit 15) and DAZ (bit 6)
    volatile double probe = 1e-310;
    const bool daz_active = probe + 0. == 0.;
    if (daz_active) {
        run("kuhn", games::Kuhn(3), 1, true);
        run("leduc", games::Leduc(), 2, true);
    } else {
        std::printf("MXCSR DAZ not effective on this target: FTZ/DAZ cases skipped\n");
    }
    _mm_setcsr(saved);
#else
    std::printf("no x86 MXCSR: FTZ/DAZ cases skipped\n");
#endif
    std::printf("engine %s: subnormal range maxima rescale exactly\n", std::string(engine_version).c_str());
    return 0;
}
