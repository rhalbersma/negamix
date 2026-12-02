// SPDX-License-Identifier: BSL-1.0
// Matrix games (negamix_rules.Matrix): matching pennies, rock-paper-scissors and the perturbed
// RPS of matrix_ladder.GAMES. The row is a hidden move of seat 0; the column ends the game.
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>

#include "../rules.hpp"

namespace negamix::games {

class Matrix {
public:
    struct State {
        std::int8_t actor;
        std::int8_t row;
        double payoff;
    };
    static constexpr std::size_t max_edges = 3;
    static constexpr BeliefModel belief = BeliefModel::matrix;

    explicit Matrix(std::string_view name) {
        if (name == "pennies" || name == "pennies-biased") {
            size_ = 2;
            set({{{1., -1., 0.}, {-1., 1., 0.}, {0., 0., 0.}}});
        } else if (name == "rps" || name == "rps-biased") {
            size_ = 3;
            set({{{0., -1., 1.}, {1., 0., -1.}, {-1., 1., 0.}}});
        } else if (name == "perturbed") {
            // (np.array(integer table) + 3) / 6
            size_ = 3;
            const int table[3][3] = {{0, -3, 3}, {3, 0, -1}, {-3, 1, 0}};
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) payoff_[a][b] = static_cast<double>(table[a][b] + 3) / 6.;
        } else {
            throw std::invalid_argument("unknown matrix game");
        }
        // Interior mixed equilibria with a non-stationary uniform zero-regret start.
        if (name == "pennies-biased" || name == "rps-biased") {
            for (int a = 0; a < size_; ++a)
                for (int b = 0; b < size_; ++b)
                    payoff_[a][b] += 0.125 * (a == 0) - 0.25 * (b == 0);
        }
    }

    State root() const noexcept { return {0, -1, 0.}; }
    static int actor(const State& s) noexcept { return s.actor; }
    static double payoff(const State& s) noexcept { return s.payoff; }
    static int channel(const State&, int) noexcept { return 0; }
    double units() const noexcept { return 1.; }
    int symbols() const noexcept { return size_; }
    int channels() const noexcept { return 1; }
    int belief_channels() const noexcept { return 3; }  // Benchmark.channels for matrix games
    std::uint64_t path_radix() const noexcept { return 16; }

    void expand(const State& s, EdgeBuffer<Matrix>& out, bool public_only) const noexcept {
        if (s.actor == 0) {
            // Both rows and columns are simultaneous; the chosen row is never public.
            const int n = public_only ? 1 : size_;
            for (int a = 0; a < n; ++a) out.push_back({1., State{1, static_cast<std::int8_t>(a), 0.}, 0});
        } else if (s.actor == 1) {
            for (int a = 0; a < size_; ++a)
                out.push_back({1., State{terminal_actor, s.row, payoff_[s.row < 0 ? 0 : s.row][a]}, a});
        }
    }

private:
    void set(const std::array<std::array<double, 3>, 3>& table) {
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) payoff_[a][b] = table[a][b];
    }
    int size_ = 0;
    double payoff_[3][3] = {};
};

}  // namespace negamix::games
