// SPDX-License-Identifier: BSL-1.0
// The three-type zero-range control of docs/depth-limited-recursive-reference.md as a game.
//
// Chance deals seat 0 one of three types A, B, C (probability 1/3 each). Seat 0 chooses out (payoff 0) or
// enter. After enter, seat 1 (no private information) chooses L or R and the player-0 payoff is
//   A: (0, 0),  B: (-1, +1),  C: (+1, -1).
// Cut at depth 1, the public state after enter is a boundary with seat-0 types {A, B, C}. With B and C
// absent from the range every rival action is an equilibrium, so B's selected deviation value is not
// determined by the scalar value: a small positive B range selects L (B gets -1), a small positive C range
// selects R (B gets +1).
#pragma once

#include <cstdint>

#include "../rules.hpp"

namespace negamix::search {

class ThreeType {
public:
    struct State {
        std::int8_t actor;
        std::int8_t type;  // -1 before the deal
        std::int8_t entered;
        double payoff;
    };
    static constexpr std::size_t max_edges = 3;
    static constexpr BeliefModel belief = BeliefModel::joint;
    static constexpr double table[3][2] = {{0., 0.}, {-1., 1.}, {1., -1.}};

    State root() const noexcept { return {chance_actor, -1, 0, 0.}; }
    static int actor(const State& s) noexcept { return s.actor; }
    static double payoff(const State& s) noexcept { return s.payoff; }
    static int channel(const State& s, int seat) noexcept { return seat == 0 && s.type >= 0 ? s.type : 0; }
    double units() const noexcept { return 1.; }
    int symbols() const noexcept { return 2; }
    int channels() const noexcept { return 3; }
    std::uint64_t path_radix() const noexcept { return 16; }

    void expand(const State& s, EdgeBuffer<ThreeType>& out, bool public_only) const noexcept {
        if (s.actor == chance_actor) {
            const int n = public_only ? 1 : 3;
            for (int t = 0; t < n; ++t) out.push_back({1. / 3., State{0, static_cast<std::int8_t>(t), 0, 0.}, no_symbol});
        } else if (s.actor == 0) {
            out.push_back({1., State{terminal_actor, s.type, 0, 0.}, 0});
            out.push_back({1., State{1, s.type, 1, 0.}, 1});
        } else if (s.actor == 1) {
            for (int a = 0; a < 2; ++a)
                out.push_back({1., State{terminal_actor, s.type, 1, public_only ? 0. : table[s.type][a]}, a});
        }
    }
};

}  // namespace negamix::search
