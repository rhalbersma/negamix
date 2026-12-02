// SPDX-License-Identifier: BSL-1.0
// Leduc hold'em (negamix_rules.Leduc): three ranks, two copies each, payoff units of 2 chips.
#pragma once

#include <algorithm>
#include <cstdint>

#include "../rules.hpp"

namespace negamix::games {

class Leduc {
public:
    struct State {
        std::int8_t actor;
        std::int8_t round;
        std::int8_t raises;
        std::int8_t checked;
        std::int8_t board;     // -1 before the flop
        std::int8_t cards[2];  // -1 when unknown (public discovery)
        std::int8_t dealt;     // 0 at the root chance node
        std::int16_t chips[2];
        double payoff;
    };
    static constexpr std::size_t max_edges = 9;
    static constexpr BeliefModel belief = BeliefModel::joint;

    Leduc() {
        // neural_only: PRIOR = 2*(2-(X==Y))/30; chance(pub) = PRIOR*(2-(X==pub)-(Y==pub))/4.
        for (int x = 0; x < 3; ++x)
            for (int y = 0; y < 3; ++y) {
                prior_[x][y] = static_cast<double>(2 * (2 - (x == y))) / 30.;
                for (int r = 0; r < 3; ++r)
                    board_[r][x][y] = prior_[x][y] * static_cast<double>(2 - (x == r) - (y == r)) / 4.;
            }
    }

    State root() const noexcept { return {chance_actor, 0, 0, 0, -1, {-1, -1}, 0, {1, 1}, 0.}; }
    static int actor(const State& s) noexcept { return s.actor; }
    static double payoff(const State& s) noexcept { return s.payoff; }
    static int channel(const State& s, int seat) noexcept { return s.cards[seat] < 0 ? 0 : s.cards[seat]; }
    double units() const noexcept { return 2.; }
    int symbols() const noexcept { return 3; }
    int channels() const noexcept { return 3; }
    std::uint64_t path_radix() const noexcept { return 16; }

    void expand(const State& s, EdgeBuffer<Leduc>& out, bool public_only) const noexcept {
        if (s.actor == terminal_actor) return;
        if (!s.dealt) {
            if (public_only) {
                out.push_back({1., State{0, 0, 0, 0, -1, {-1, -1}, 1, {1, 1}, 0.}, no_symbol});
                return;
            }
            for (std::int8_t a = 0; a < 3; ++a)
                for (std::int8_t b = 0; b < 3; ++b)
                    out.push_back({prior_[a][b], State{0, 0, 0, 0, -1, {a, b}, 1, {1, 1}, 0.}, no_symbol});
            return;
        }
        if (s.actor == chance_actor) {
            for (std::int8_t rank = 0; rank < 3; ++rank) {
                const double weight = public_only ? 1. : board_[rank][s.cards[0]][s.cards[1]] / prior_[s.cards[0]][s.cards[1]];
                if (weight > 0.)
                    out.push_back({weight, State{0, 1, 0, 0, rank, {s.cards[0], s.cards[1]}, 1,
                                                 {s.chips[0], s.chips[1]}, 0.}, rank});
            }
            return;
        }
        const int actor = s.actor;
        const int other = 1 - actor;
        const int owing = s.chips[other] - s.chips[actor];
        std::int16_t paid[2] = {s.chips[0], s.chips[1]};
        paid[actor] = static_cast<std::int16_t>(paid[actor] + owing);
        int a = 0;
        auto emit = [&](int owner, const std::int16_t* chips, int raises, bool check, double payoff) {
            out.push_back({1., State{static_cast<std::int8_t>(owner), s.round, static_cast<std::int8_t>(raises),
                                     static_cast<std::int8_t>(check), s.board, {s.cards[0], s.cards[1]}, 1,
                                     {chips[0], chips[1]}, payoff}, a++});
        };
        if (owing) emit(terminal_actor, s.chips, s.raises, false,
                        static_cast<double>(std::min(s.chips[0], s.chips[1]) * (other == 0 ? 1 : -1)));
        if (owing || s.checked) {
            if (s.round == 0) {
                emit(chance_actor, paid, 0, false, 0.);
            } else {
                int sign = 0;
                if (!public_only) {
                    const int s0 = s.cards[0] + 3 * (s.cards[0] == s.board);
                    const int s1 = s.cards[1] + 3 * (s.cards[1] == s.board);
                    sign = static_cast<int>(s0 > s1) - static_cast<int>(s0 < s1);
                }
                emit(terminal_actor, paid, 0, false, static_cast<double>(paid[0] * sign));
            }
        } else {
            emit(other, s.chips, s.raises, true, 0.);
        }
        if (s.raises < 2) {
            paid[actor] = static_cast<std::int16_t>(paid[actor] + (s.round == 0 ? 2 : 4));
            emit(other, paid, s.raises + 1, false, 0.);
        }
    }

private:
    double prior_[3][3];
    double board_[3][3][3];
};

}  // namespace negamix::games
