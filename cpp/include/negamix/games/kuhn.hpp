// SPDX-License-Identifier: BSL-1.0
// Kuhn poker with 3 or 13 ranks (negamix_rules.Kuhn, kuhn_ladder NEXT/OWNERS).
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "../numeric.hpp"
#include "../rules.hpp"

namespace negamix::games {

class Kuhn {
public:
    struct State {
        std::int8_t actor;
        std::int8_t node;      // kuhn_ladder betting node 0..3 (data[0])
        std::int8_t cards[2];
        double payoff;
    };
    static constexpr int max_ranks = 13;
    static constexpr std::size_t max_edges = max_ranks * (max_ranks - 1);
    static constexpr BeliefModel belief = BeliefModel::joint;

    explicit Kuhn(int ranks = 3) : ranks_(ranks) {
        if (ranks < 2 || ranks > max_ranks) throw std::invalid_argument("Kuhn ranks out of range");
        for (int a = 0; a < ranks; ++a)  // itertools.permutations(range(ranks), 2)
            for (int b = 0; b < ranks; ++b)
                if (a != b) deals_.push_back({static_cast<std::int8_t>(a), static_cast<std::int8_t>(b)});
        mass_.assign(deals_.size(), 1. / static_cast<double>(deals_.size()));
        if (ranks != 3) mass_[0] += 1. - pairwise_sum(mass_.data(), mass_.size());
    }

    State root() const noexcept { return {chance_actor, 0, {-1, -1}, 0.}; }
    static int actor(const State& s) noexcept { return s.actor; }
    static double payoff(const State& s) noexcept { return s.payoff; }
    static int channel(const State& s, int seat) noexcept { return s.cards[seat] < 0 ? 0 : s.cards[seat]; }
    double units() const noexcept { return 1.; }
    int symbols() const noexcept { return 2; }
    int channels() const noexcept { return ranks_; }
    std::uint64_t path_radix() const noexcept { return ranks_ == 3 ? 16 : 256; }
    int observation(const State& s, std::span<const int>) const noexcept { return s.node; }

    void expand(const State& s, EdgeBuffer<Kuhn>& out, bool public_only) const noexcept {
        static constexpr int next[4][2] = {{1, 2}, {4, 3}, {5, 6}, {7, 8}};
        static constexpr int owners[4] = {0, 1, 1, 0};
        if (s.actor == chance_actor) {
            const std::size_t n = public_only ? 1 : deals_.size();
            for (std::size_t k = 0; k < n; ++k)
                out.push_back({mass_[k], State{0, 0, {deals_[k][0], deals_[k][1]}, 0.}, no_symbol});
        } else if (s.actor >= 0) {
            for (int a = 0; a < 2; ++a) {
                const int h = next[s.node][a];
                if (h < 4) {
                    out.push_back({1., State{static_cast<std::int8_t>(owners[h]), static_cast<std::int8_t>(h),
                                             {s.cards[0], s.cards[1]}, 0.}, a});
                } else {
                    const double show = public_only ? 0. : (s.cards[0] > s.cards[1] ? 1. : -1.);
                    const double table[5] = {show, 1., 2. * show, -1., 2. * show};
                    out.push_back({1., State{terminal_actor, s.node, {s.cards[0], s.cards[1]}, table[h - 4]}, a});
                }
            }
        }
    }

    const std::vector<double>& deal_mass() const noexcept { return mass_; }

private:
    int ranks_;
    std::vector<std::array<std::int8_t, 2>> deals_;
    std::vector<double> mass_;
};

}  // namespace negamix::games
