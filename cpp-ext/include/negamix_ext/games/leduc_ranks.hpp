// SPDX-License-Identifier: BSL-1.0
// Leduc hold'em with N ranks (two copies each): LP13 for N = 13, and N = 3 reproduces games::Leduc exactly.
//
// Rules as games::Leduc (negamix_rules.Leduc) with the deck generalized to 2N cards:
//   * deal: ordered private cards (x, y) with probability 2 (2 - [x = y]) / (2N (2N - 1)); dealt in two private chance
//     steps (x, then y given x) so that a history path needs at most N + 1 slots per edge and the 64-bit path identity
//     of the pinned engine (radix 16) suffices; the histories, their order and their absolute chance are those of
//     the single N^2-way deal;
//   * board (public chance between the rounds): rank r with probability (2 - [x = r] - [y = r]) / (2N - 2);
//   * betting: ante 1, raises of 2 (round 1) and 4 (round 2), at most two raises per round; showdown: a pair with the
//     board beats any non-pair, otherwise the higher rank wins; payoff units of 2 chips.
// No observation labels: public states are numbered in depth-first discovery order, as for games::Leduc.
#pragma once

#include <algorithm>
#include <cstdint>

#include <negamix/rules.hpp>

namespace negamix::ext::games {

template <int N>
class LeducRanks {
    static_assert(N >= 2 && N <= 15);

public:
    struct State {
        std::int8_t actor;
        std::int8_t round;
        std::int8_t raises;
        std::int8_t checked;
        std::int8_t board;     // -1 before the flop
        std::int8_t cards[2];  // -1 when unknown (public discovery)
        std::int8_t dealt;     // 0 root, 1 seat 0 dealt, 2 both dealt
        std::int16_t chips[2];
        double payoff;
    };
    static constexpr std::size_t max_edges = N > 9 ? N : 9;
    static constexpr BeliefModel belief = BeliefModel::joint;

    LeducRanks() {
        const double cards = 2. * N;
        for (int x = 0; x < N; ++x) {
            first_[x] = 2. / cards;
            for (int y = 0; y < N; ++y) {
                second_[x][y] = static_cast<double>(2 - (x == y)) / (cards - 1.);
                prior_[x][y] = static_cast<double>(2 * (2 - (x == y))) / (cards * (cards - 1.));
                for (int r = 0; r < N; ++r)
                    board_[r][x][y] = static_cast<double>(2 - (x == r) - (y == r)) / (cards - 2.);
            }
        }
    }

    State root() const noexcept { return {chance_actor, 0, 0, 0, -1, {-1, -1}, 0, {1, 1}, 0.}; }
    static int actor(const State& s) noexcept { return s.actor; }
    static double payoff(const State& s) noexcept { return s.payoff; }
    static int channel(const State& s, int seat) noexcept { return s.cards[seat] < 0 ? 0 : s.cards[seat]; }
    double units() const noexcept { return 2.; }
    int symbols() const noexcept { return N; }
    int channels() const noexcept { return N; }
    std::uint64_t path_radix() const noexcept { return 16; }
    double prior(int x, int y) const noexcept { return prior_[x][y]; }

    void expand(const State& s, EdgeBuffer<LeducRanks>& out, bool public_only) const noexcept {
        if (s.actor == terminal_actor) return;
        if (s.dealt < 2) {
            if (public_only) {
                out.push_back({1., State{0, 0, 0, 0, -1, {-1, -1}, 2, {1, 1}, 0.}, no_symbol});
                return;
            }
            if (s.dealt == 0) {
                for (std::int8_t x = 0; x < N; ++x)
                    out.push_back({first_[x], State{chance_actor, 0, 0, 0, -1, {x, -1}, 1, {1, 1}, 0.}, no_symbol});
            } else {
                for (std::int8_t y = 0; y < N; ++y)
                    out.push_back({second_[s.cards[0]][y], State{0, 0, 0, 0, -1, {s.cards[0], y}, 2, {1, 1}, 0.},
                                   no_symbol});
            }
            return;
        }
        if (s.actor == chance_actor) {
            for (std::int8_t rank = 0; rank < N; ++rank) {
                const double weight = public_only ? 1. : board_[rank][s.cards[0]][s.cards[1]];
                if (weight > 0.)
                    out.push_back({weight, State{0, 1, 0, 0, rank, {s.cards[0], s.cards[1]}, 2,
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
                                     static_cast<std::int8_t>(check), s.board, {s.cards[0], s.cards[1]}, 2,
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
                    const int s0 = s.cards[0] + N * (s.cards[0] == s.board);
                    const int s1 = s.cards[1] + N * (s.cards[1] == s.board);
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
    double first_[N];
    double second_[N][N];
    double prior_[N][N];
    double board_[N][N][N];
};

}  // namespace negamix::ext::games
