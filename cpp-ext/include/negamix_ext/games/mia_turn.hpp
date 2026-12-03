// SPDX-License-Identifier: BSL-1.0
// One turn of two-seat, one-hand cash-game Mia as an extensive-form game (perfect recall), for the reduced Mia of the
// calibration controller (research/calibration-controller training/mia.py): public turn states (previous claim c,
// throws n) form a DAG linked by scalar continuation values, and every turn is a local signalling game.
//
// Turn (c, n), seat 0 = the roller (sender), seat 1 = the receiver, payoffs in cash units to the roller:
//   * throw j = 0 .. n-1: a private roll x ~ q (21 ranks, Mia order, probability multiplicity / 36);
//   * the roller claims m in {c+1 .. 20} (public; k = 20 - c claims) or, if j + 1 < n, rerolls (public);
//   * the receiver, seeing (j, m), challenges or accepts; the top claim (Mia, 20) must be challenged;
//   * challenge: +-1 (top claim) or +-0.5 (otherwise), + if the current roll x >= claim;
//   * accept: the receiver becomes the next roller of turn (m, j + 1); the roller gets continuation[j][m] (in the
//     controller's convention, minus the next turn's value to its roller).
// Perfect recall: the roller's information set at throw j is (public state, all rolls of this turn); the controller's
// reduced roller conditions on the current roll only. Earlier rolls are payoff-irrelevant, so local values and best
// responses coincide; a reduced strategy maps to this game by ignoring earlier rolls (tested). Channels: rolls so far
// as a base-21 number, offset per throw (21, 21 + 441, 21 + 441 + 9261 channels for n = 1, 2, 3); the receiver has one.
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <negamix/rules.hpp>

namespace negamix::ext::games {

class MiaTurn {
public:
    static constexpr int ranks = 21;
    static constexpr int top = ranks - 1;
    static constexpr std::array<int, ranks> faces = {31, 32, 41, 42, 43, 51, 52, 53, 54, 61, 62, 63, 64, 65,
                                                     11, 22, 33, 44, 55, 66, 21};

    struct State {
        std::int8_t actor;
        std::int8_t stage;  // 0 roll, 1 roller, 2 receiver, 3 terminal
        std::int8_t throw_;
        std::int8_t roll;   // current roll, -1 unknown (public discovery)
        std::int8_t claim;  // claim slot m (0 .. k-1), -1 none
        std::int16_t channel;
        std::int32_t history;  // rolls of this turn, base 21
        double payoff;
    };
    static constexpr std::size_t max_edges = ranks + 1;
    static constexpr BeliefModel belief = BeliefModel::factored;

    // continuation: n rows of k values (row j, claim slot m); the top claim's entry is unused.
    MiaTurn(int previous, int throws, std::vector<double> continuation)
        : previous_(previous), throws_(throws), claims_(top - previous), continuation_(std::move(continuation)) {
        if (previous < -1 || previous >= top || throws < 1 || throws > 3)
            throw std::invalid_argument("Mia turn needs -1 <= previous < 20 and 1 <= throws <= 3");
        if (continuation_.size() != static_cast<std::size_t>(throws_ * claims_))
            throw std::invalid_argument("continuation must have throws x claims entries");
        for (int x = 0; x < ranks; ++x) q_[x] = (faces[x] / 10 == faces[x] % 10 ? 1. : 2.) / 36.;
        int offset = 0, level = 1;
        for (int j = 0; j < 3; ++j) {
            offset_[j] = offset;
            level *= ranks;
            offset += level;
            if (j < throws_) channels_ = offset;
        }
    }

    State root() const noexcept { return {chance_actor, 0, 0, -1, -1, 0, 0, 0.}; }
    static int actor(const State& s) noexcept { return s.actor; }
    static double payoff(const State& s) noexcept { return s.payoff; }
    static int channel(const State& s, int seat) noexcept { return seat == 0 ? s.channel : 0; }
    double units() const noexcept { return 1.; }   // cash units (controller: 1 cash = 2 BB)
    int symbols() const noexcept { return claims_ + 1; }
    int channels() const noexcept { return channels_; }
    std::uint64_t path_radix() const noexcept { return 32; }
    int claims() const noexcept { return claims_; }
    int throws() const noexcept { return throws_; }
    double probability(int x) const noexcept { return q_[x]; }

    // Roller's payoff of a challenged claim slot m with current roll x.
    double challenge(int x, int m) const noexcept {
        const int claim = previous_ + 1 + m;
        return (x >= claim ? 1. : -1.) * (claim == top ? 1. : .5);
    }

    void expand(const State& s, EdgeBuffer<MiaTurn>& out, bool public_only) const noexcept {
        switch (s.stage) {
        case 0:
            if (public_only) {
                out.push_back({1., State{0, 1, s.throw_, -1, -1, 0, 0, 0.}, no_symbol});
                return;
            }
            for (std::int8_t x = 0; x < ranks; ++x) {
                const std::int32_t history = s.history * ranks + x;
                out.push_back({q_[x], State{0, 1, s.throw_, x, -1, static_cast<std::int16_t>(offset_[s.throw_] + history),
                                            history, 0.}, no_symbol});
            }
            return;
        case 1:
            for (std::int8_t m = 0; m < claims_; ++m)
                out.push_back({1., State{1, 2, s.throw_, s.roll, m, s.channel, s.history, 0.}, m});
            if (s.throw_ + 1 < throws_)
                out.push_back({1., State{chance_actor, 0, static_cast<std::int8_t>(s.throw_ + 1), -1, -1, 0, s.history, 0.},
                               claims_});
            return;
        case 2: {
            const double contest = public_only ? 0. : challenge(s.roll, s.claim);
            out.push_back({1., State{terminal_actor, 3, s.throw_, s.roll, s.claim, s.channel, s.history, contest}, 0});
            if (s.claim + 1 < claims_)
                out.push_back({1., State{terminal_actor, 3, s.throw_, s.roll, s.claim, s.channel, s.history,
                                         continuation_[static_cast<std::size_t>(s.throw_ * claims_ + s.claim)]}, 1});
            return;
        }
        default:
            return;
        }
    }

private:
    int previous_, throws_, claims_;
    std::vector<double> continuation_;
    std::array<double, ranks> q_{};
    std::array<int, 3> offset_{};
    int channels_ = 0;
};

}  // namespace negamix::ext::games
