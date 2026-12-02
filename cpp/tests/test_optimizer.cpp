// SPDX-License-Identifier: BSL-1.0
// Arithmetic primitives and the optimizer update on a hand-checked example.
#include <cmath>

#include "check.hpp"
#include "negamix/negamix.hpp"

using namespace negamix;

int main() {
    // Exponentiation by squaring: x^5 = (1*x) * ((x*x)*(x*x)).
    const double x = 0.9375;
    CHECK(int_power(x, 5) == (1. * x) * ((x * x) * (x * x)));
    CHECK(int_power(x, 0) == 1.);
    CHECK(int_power(2., -2) == 0.25);
    // numba max select: max(0, -0.0) is +0.
    CHECK(!std::signbit(numba_max(0., -0.)));
    // Pairwise sum: blocks of eight accumulators, recursive halves above 128.
    std::vector<double> v(200);
    for (std::size_t k = 0; k < v.size(); ++k) v[k] = 1. / static_cast<double>(k + 3);
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = v[static_cast<std::size_t>(j)];
    for (std::size_t i = 8; i < 96; i += 8)
        for (int j = 0; j < 8; ++j) r[j] += v[i + static_cast<std::size_t>(j)];
    const double left = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (int j = 0; j < 8; ++j) r[j] = v[96 + static_cast<std::size_t>(j)];
    for (std::size_t i = 104; i < 200; i += 8)
        for (int j = 0; j < 8; ++j) r[j] += v[i + static_cast<std::size_t>(j)];
    const double right = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    CHECK(pairwise_sum(v.data(), v.size()) == left + right);
    // Schedules and discounting.
    CHECK(std::holds_alternative<PredictiveDcfrPlus>(schedule_named("pdcfr+")));
    CHECK(discount(0, 2.3, 1.) == 0.);
    CHECK(discount(3, 1.5, 1.) == std::pow(3., 1.5) / (std::pow(3., 1.5) + 1.));
    // CFR+ on a single two-action row: regrets clip at zero, the policy is regret matching.
    StrategicTable table(1, 2);
    auto s = table.view();
    s.current[0] = s.current[1] = .5;
    const std::int64_t counts[1] = {2}, seats[1] = {0};
    const double q[2] = {1., -1.}, weighted[2] = {.5, .5};
    apply_seat(s, q, weighted, counts, seats, 0, CfrPlus{0., 0., 1}, 1, 1);
    CHECK(s.regret[0] == 1. && s.regret[1] == 0.);
    CHECK(s.current[0] == 1. && s.current[1] == 0.);
    CHECK(s.innovation[0] == 1. && s.innovation[1] == -1.);
    CHECK(s.average[0] == .5 && s.average[1] == .5);  // fade (0/1)^1 = 0 at t = 1
    // Uniform initial state.
    const std::int64_t mixed[2] = {2, 3};
    auto u = StrategicTable::uniform(mixed, 3);
    CHECK(u.view().current[0] == .5 && u.view().current[2] == 0. && u.view().current[3] == 1. / 3.);
    return 0;
}
