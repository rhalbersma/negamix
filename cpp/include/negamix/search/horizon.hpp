// SPDX-License-Identifier: BSL-1.0
// Search horizons: explicit public-state boundaries for depth-limited recursive search.
//
// A horizon is a set of cut observations (public decision states). A traversal stops at the first
// decision history whose observation is cut; every hidden history of that public state stops there, so
// the cut is constant over a public state and complete information sets are retained on both sides.
// Depth is the public strategic decision depth: the number of decision histories on the path (chance
// is traversed and does not count). Every benchmark game has a unique public path per observation, so
// the depth of an observation is well defined; `observation_depths` verifies this.
//
// Balanced horizons cut every observation at one depth. Any other cut set (a per-public-state depth
// assignment, a selectively deepened public state) is also a horizon: this is the interface prepared for
// unbalanced trees and corrective re-search (`deepen_at`), which the balanced reference does not use.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "../implicit_game.hpp"

namespace negamix::search {

struct Horizon {
    std::vector<std::uint8_t> cut;  // per observation; empty = full depth
    std::string label = "full";

    bool full() const noexcept {
        for (auto c : cut)
            if (c) return false;
        return true;
    }
    bool stops(std::int32_t observation) const noexcept {
        return observation >= 0 && static_cast<std::size_t>(observation) < cut.size() &&
               cut[static_cast<std::size_t>(observation)] != 0;
    }
};

// Number of decision histories preceding each observation (consistent over all its histories).
template <GameRules R>
std::vector<int> observation_depths(const ImplicitGame<R>& game) {
    std::vector<int> depth(static_cast<std::size_t>(game.observations()), -1);
    using Ctx = typename ImplicitGame<R>::Ctx;
    auto visit = [&](auto&& self, const Ctx& ctx, int d) -> void {
        const int actor = R::actor(ctx.state);
        if (actor == terminal_actor) return;
        std::int32_t info = -1;
        if (actor >= 0) {
            const auto o = static_cast<std::size_t>(game.observation(ctx));
            if (depth[o] < 0) depth[o] = d;
            else if (depth[o] != d) throw std::logic_error("public decision depth differs within an observation");
            info = game.info(ctx);
        }
        EdgeBuffer<R> edges;
        game.expand(ctx, edges);
        for (std::size_t a = 0; a < edges.size(); ++a)
            self(self, game.child(ctx, static_cast<int>(a), edges[a], actor, info), d + (actor >= 0));
    };
    visit(visit, game.root(), 0);
    return depth;
}

inline Horizon full_horizon() { return {}; }

// Cut every observation at public decision depth >= d (only depth d is ever reached).
template <GameRules R>
Horizon balanced_horizon(const ImplicitGame<R>& game, int d) {
    if (d < 0) throw std::invalid_argument("horizon depth must be nonnegative");
    const auto depth = observation_depths(game);
    Horizon h;
    h.cut.assign(depth.size(), 0);
    for (std::size_t o = 0; o < depth.size(); ++o) h.cut[o] = depth[o] >= d;
    h.label = "d" + std::to_string(d);
    return h;
}

// Cut where `pred(state, depth)` holds at a decision history; must be constant per observation.
template <GameRules R, class Pred>
Horizon predicate_horizon(const ImplicitGame<R>& game, Pred pred, std::string label) {
    using Ctx = typename ImplicitGame<R>::Ctx;
    std::vector<int> flag(static_cast<std::size_t>(game.observations()), -1);
    auto visit = [&](auto&& self, const Ctx& ctx, int d) -> void {
        const int actor = R::actor(ctx.state);
        if (actor == terminal_actor) return;
        std::int32_t info = -1;
        if (actor >= 0) {
            const auto o = static_cast<std::size_t>(game.observation(ctx));
            const int f = pred(ctx.state, d) ? 1 : 0;
            if (flag[o] < 0) flag[o] = f;
            else if (flag[o] != f) throw std::logic_error("horizon splits a public observation");
            info = game.info(ctx);
        }
        EdgeBuffer<R> edges;
        game.expand(ctx, edges);
        for (std::size_t a = 0; a < edges.size(); ++a)
            self(self, game.child(ctx, static_cast<int>(a), edges[a], actor, info), d + (actor >= 0));
    };
    visit(visit, game.root(), 0);
    Horizon h;
    h.cut.resize(flag.size());
    for (std::size_t o = 0; o < flag.size(); ++o) h.cut[o] = flag[o] == 1;
    h.label = std::move(label);
    return h;
}

// Explicit cut set (a per-public-state depth assignment).
inline Horizon explicit_horizon(std::size_t observations, const std::vector<std::int32_t>& cut, std::string label) {
    Horizon h;
    h.cut.assign(observations, 0);
    for (auto o : cut) {
        if (o < 0 || static_cast<std::size_t>(o) >= observations) throw std::invalid_argument("cut observation out of range");
        h.cut[static_cast<std::size_t>(o)] = 1;
    }
    h.label = std::move(label);
    return h;
}

// S3 hook: deepen one public boundary state by one public decision level. The observation is no longer
// cut; the decision observations whose public parent path passes through it with exactly one more decision
// become cut. Other boundaries are unchanged, so the result is an unbalanced horizon.
template <GameRules R>
Horizon deepen_at(const ImplicitGame<R>& game, const Horizon& h, std::int32_t observation) {
    if (!h.stops(observation)) throw std::invalid_argument("deepen_at needs a cut observation");
    const auto depth = observation_depths(game);
    const auto& paths = game.public_paths();
    const auto& base = paths[static_cast<std::size_t>(observation)];
    Horizon out = h;
    out.cut[static_cast<std::size_t>(observation)] = 0;
    for (std::size_t o = 0; o < paths.size(); ++o) {
        const auto& p = paths[o];
        if (p.size() <= base.size() || !std::equal(base.begin(), base.end(), p.begin())) continue;
        if (depth[o] == depth[static_cast<std::size_t>(observation)] + 1) out.cut[o] = 1;
    }
    out.label = h.label + "+" + std::to_string(observation);
    return out;
}

}  // namespace negamix::search
