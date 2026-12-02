// SPDX-License-Identifier: BSL-1.0
// Belief / value / CFV targets: procedural and materialized traversals agree bitwise; posterior
// consistency checks.
#include <cmath>
#include <string_view>

#include "check.hpp"
#include "negamix/negamix.hpp"

using namespace negamix;

template <class R>
void run(const R& rules, std::string_view name) {
    ImplicitGame<R> game(rules);
    Materialized<R> arrays(game);
    PublicBeliefs<R> beliefs(game);
    const auto records = beliefs.decision_records();
    const auto w = static_cast<std::size_t>(game.width());
    std::size_t decisions = 0;
    for (std::uint64_t seed = 1; seed <= 2; ++seed) {
        const auto p = random_policy(game.counts(), w, seed);
        std::vector<double> reach(beliefs.observations() * 2 * beliefs.channels());
        beliefs.inputs(p.data(), reach.data());
        const auto a = beliefs.targets_procedural(p.data(), reach.data());
        const auto b = beliefs.targets_materialized(arrays, records, p.data(), reach.data());
        CHECK(bitwise_equal(a.value, b.value));
        CHECK(bitwise_equal(a.cfv, b.cfv));
        CHECK(bitwise_equal(a.conditional, b.conditional));
        CHECK(bitwise_equal(a.opponent_mass, b.opponent_mass));
        CHECK(bitwise_equal(a.weight, b.weight));
        CHECK(a.reachable == b.reachable);
        for (double x : a.cfv) CHECK(std::isfinite(x));
        decisions = records.size();
    }
    CHECK(decisions == game.decision_histories());
    std::printf("%-10s targets bitwise (%zu observations, %zu channels)\n", name.data(), beliefs.observations(),
                beliefs.channels());
}

int main() {
    for (std::string_view name : game_names) std::visit([&](const auto& rules) { run(rules, name); }, rules_named(name));
    return 0;
}
