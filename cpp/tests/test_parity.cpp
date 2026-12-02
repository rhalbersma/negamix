// SPDX-License-Identifier: BSL-1.0
// Procedural (regenerated) and materialized (stored) topology give bitwise identical strategic
// states and best responses in every game, from the uniform start and from random policies.
#include <string_view>

#include "check.hpp"
#include "negamix/negamix.hpp"

using namespace negamix;

template <class R>
void run(const R& rules, std::string_view name, int rounds) {
    ImplicitGame<R> game(rules);
    Procedural<R> proc(game);
    Materialized<R> arrays(game);
    const auto w = static_cast<std::size_t>(game.width());
    for (const char* schedule : {"cfr+", "pdcfr+", "dcfr", "dcfr+"}) {
        auto a = StrategicTable::uniform(game.counts(), w), b = StrategicTable::uniform(game.counts(), w);
        std::visit(
            [&](const auto& s) {
                proc.advance(a.view(), s, 0, rounds);
                arrays.advance(b.view(), s, 0, rounds);
            },
            schedule_named(schedule));
        const std::size_t n = 4 * game.rows() * w;
        CHECK(bitwise_equal(a.view().current, b.view().current, n));
        std::vector<double> avg(game.rows() * w);
        normalize_policy(a.view().average, avg.data(), game.counts().data(), game.rows(), w);
        const auto x = proc.best_responses(avg.data()), y = arrays.best_responses(avg.data());
        CHECK(x == y);
        std::printf("%-10s %-7s %4d rounds: bitwise, exploit %.6g\n", name.data(), schedule, rounds,
                    proc.exploit(avg.data()));
    }
    for (std::uint64_t seed = 1; seed <= 3; ++seed) {
        const auto p = random_policy(game.counts(), w, seed);
        CHECK(proc.best_responses(p.data()) == arrays.best_responses(p.data()));
        for (int seat = 0; seat < 2; ++seat) {
            const double r1 = proc.seat_values(p.data(), seat);
            arrays.forward(p.data());
            const double r2 = arrays.evaluate(p.data(), seat);
            CHECK(r1 == r2);
            CHECK(bitwise_equal(proc.workspace().q, arrays.workspace().q));
            proc.realization(p.data());
            arrays.realization(p.data());
            CHECK(bitwise_equal(proc.workspace().weighted, arrays.workspace().weighted));
        }
    }
}

int main() {
    for (std::string_view name : game_names) {
        const int rounds = name == "ld6" ? 20 : 200;
        std::visit([&](const auto& rules) { run(rules, name, rounds); }, rules_named(name));
    }
    return 0;
}
