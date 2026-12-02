// SPDX-License-Identifier: BSL-1.0
// Perfect-recall six-sided Liar Die (training/ld6.py: LD6Rules, LD6Procedural).
//
// Public sequence: claims 1..6 and accepts 0. The acting seat of a public sequence of length L
// is ((L + 1) / 2) % 2; even L is a claim decision, odd L a response (slot 0 doubt, slot 1
// accept, absent after claim 6). Each claimant first rolls a private die (chance, 1/6 each).
// The private channel of a seat is the base-6 index of its complete own roll tuple.
#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

#include "../rules.hpp"

namespace negamix::games {

class LD6 {
public:
    static constexpr int faces = 6;
    struct State {
        std::int8_t actor;
        std::int8_t length;      // public sequence length
        std::int8_t last_claim;  // 0 before the first claim
        std::int8_t die;         // latest roll (data[-1])
        std::int8_t rolls[2];    // own roll counts
        std::int16_t own[2];     // own roll channels (base-6 digits)
        double payoff;
    };
    static constexpr std::size_t max_edges = faces;
    static constexpr BeliefModel belief = BeliefModel::factored;

    LD6() {
        // ld6.PUBLIC: every public decision state in depth-first, action-slot order.
        std::vector<int> seq;
        auto walk = [&](auto&& self) -> void {
            observation_.emplace(seq, static_cast<int>(observation_.size()));
            const int last = last_claim(seq);
            if (seq.size() % 2 == 0) {
                for (int claim = last + 1; claim <= faces; ++claim) {
                    seq.push_back(claim);
                    self(self);
                    seq.pop_back();
                }
            } else if (seq.back() < faces) {
                seq.push_back(0);
                self(self);
                seq.pop_back();
            }
        };
        walk(walk);
    }

    State root() const noexcept { return {chance_actor, 0, 0, 0, {0, 0}, {0, 0}, 0.}; }
    static int actor(const State& s) noexcept { return s.actor; }
    static double payoff(const State& s) noexcept { return s.payoff; }
    static int channel(const State& s, int seat) noexcept { return s.own[seat]; }
    static int private_length(const State& s, int seat) noexcept { return s.rolls[seat]; }
    double units() const noexcept { return 1.; }
    int symbols() const noexcept { return faces + 1; }
    int channels() const noexcept { return faces * faces * faces; }
    int type_radix() const noexcept { return faces; }
    std::uint64_t path_radix() const noexcept { return 8; }

    int observation(const State&, std::span<const int> public_sequence) const {
        const auto it = observation_.find(std::vector<int>(public_sequence.begin(), public_sequence.end()));
        if (it == observation_.end()) throw std::logic_error("LD6 public state outside PUBLIC");
        return it->second;
    }
    int public_states() const noexcept { return static_cast<int>(observation_.size()); }

    static int seat_of(int length) noexcept { return (length + 1) / 2 % 2; }

    void expand(const State& s, EdgeBuffer<LD6>& out, bool public_only) const noexcept {
        if (s.actor == chance_actor) {
            // The roll belongs to the next claimant, the actor of this public state.
            const int claimant = seat_of(s.length);
            const int n = public_only ? 1 : faces;
            for (int die = 1; die <= n; ++die) {
                State child = s;
                child.actor = static_cast<std::int8_t>(claimant);
                child.die = static_cast<std::int8_t>(die);
                child.rolls[claimant] = static_cast<std::int8_t>(s.rolls[claimant] + 1);
                child.own[claimant] = static_cast<std::int16_t>(faces * s.own[claimant] + die - 1);
                out.push_back({roll, child, no_symbol});
            }
        } else if (s.actor >= 0 && s.length % 2 == 0) {
            for (int claim = s.last_claim + 1; claim <= faces; ++claim) {
                State child = s;
                child.actor = static_cast<std::int8_t>(1 - s.actor);
                child.length = static_cast<std::int8_t>(s.length + 1);
                child.last_claim = static_cast<std::int8_t>(claim);
                out.push_back({1., child, claim});
            }
        } else if (s.actor >= 0) {
            State doubt = s;
            doubt.actor = terminal_actor;
            doubt.payoff = public_only ? 0. : doubt_payoff(s);
            out.push_back({1., doubt, no_symbol});
            if (s.last_claim < faces) {
                State accept = s;
                accept.actor = chance_actor;
                accept.length = static_cast<std::int8_t>(s.length + 1);
                out.push_back({1., accept, 0});
            }
        }
    }

private:
    static constexpr double roll = 1. / faces;

    // ld6.doubt_payoff: the claimant wins iff the latest roll is at least the claim.
    static double doubt_payoff(const State& s) noexcept {
        const int claims = (s.length + 1) / 2;
        const int claimant = (claims - 1) % 2;
        const int winner = s.die >= s.last_claim ? claimant : 1 - claimant;
        return winner == 0 ? 1. : -1.;
    }
    static int last_claim(const std::vector<int>& seq) noexcept {
        int last = 0;
        for (std::size_t k = 0; k < seq.size(); k += 2) last = seq[k];
        return last;
    }

    std::map<std::vector<int>, int> observation_;
};

}  // namespace negamix::games
