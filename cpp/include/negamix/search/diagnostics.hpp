// SPDX-License-Identifier: BSL-1.0
// Exact full-game diagnostics used by the search reports: counterfactual mass per information set
// (sum over its histories of chance * rival reach) and public reach per observation (sum over its decision
// histories of chance * x_0 * x_1). Brute-force history enumeration, also used to check backups.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "../implicit_game.hpp"

namespace negamix::search {

template <GameRules R>
struct ReachStatistics {
    std::vector<double> mass;    // [rows] counterfactual mass of each row for its acting seat
    std::vector<double> public_reach;  // [observations]
    std::vector<double> own;     // [rows] own realization reach (perfect recall: constant over the row)
};

template <GameRules R>
ReachStatistics<R> reach_statistics(const ImplicitGame<R>& game, const double* p) {
    using Ctx = typename ImplicitGame<R>::Ctx;
    ReachStatistics<R> out;
    out.mass.assign(game.rows(), 0.);
    out.own.assign(game.rows(), 0.);
    out.public_reach.assign(static_cast<std::size_t>(game.observations()), 0.);
    const auto w = static_cast<std::size_t>(game.width());
    auto visit = [&](auto&& self, const Ctx& ctx, double r0, double r1) -> void {
        const int actor = R::actor(ctx.state);
        if (actor == terminal_actor) return;
        std::int32_t info = -1;
        if (actor >= 0) {
            info = game.info(ctx);
            const auto i = static_cast<std::size_t>(info);
            out.mass[i] += ctx.chance * (actor == 0 ? r1 : r0);
            out.own[i] = actor == 0 ? r0 : r1;
            out.public_reach[static_cast<std::size_t>(game.observation(ctx))] += ctx.chance * r0 * r1;
        }
        EdgeBuffer<R> edges;
        game.expand(ctx, edges);
        for (std::size_t a = 0; a < edges.size(); ++a) {
            const Ctx child = game.child(ctx, static_cast<int>(a), edges[a], actor, info);
            if (actor == 0) self(self, child, r0 * p[static_cast<std::size_t>(info) * w + a], r1);
            else if (actor == 1) self(self, child, r0, r1 * p[static_cast<std::size_t>(info) * w + a]);
            else self(self, child, r0, r1);
        }
    };
    visit(visit, game.root(), 1., 1.);
    return out;
}

// Brute-force seat-i counterfactual action values by explicit history enumeration: for every decision
// history of seat i and action a, chance * rival reach * (subtree value under p). Independent of the
// backups' recursion order (values are computed per history by a separate recursion).
template <GameRules R>
std::vector<double> brute_counterfactual_values(const ImplicitGame<R>& game, const double* p, int seat) {
    using Ctx = typename ImplicitGame<R>::Ctx;
    const auto w = static_cast<std::size_t>(game.width());
    std::vector<double> q(game.rows() * w, 0.);
    auto value = [&](auto&& self, const Ctx& ctx) -> double {
        const int actor = R::actor(ctx.state);
        if (actor == terminal_actor) return R::payoff(ctx.state) / game.rules().units();
        const std::int32_t info = actor >= 0 ? game.info(ctx) : -1;
        EdgeBuffer<R> edges;
        game.expand(ctx, edges);
        double v = 0.;
        for (std::size_t a = 0; a < edges.size(); ++a) {
            const Ctx child = game.child(ctx, static_cast<int>(a), edges[a], actor, info);
            const double prob = actor == chance_actor ? edges[a].probability : p[static_cast<std::size_t>(info) * w + a];
            v += prob * self(self, child);
        }
        return v;
    };
    auto walk = [&](auto&& self, const Ctx& ctx, double rival) -> void {
        const int actor = R::actor(ctx.state);
        if (actor == terminal_actor) return;
        const std::int32_t info = actor >= 0 ? game.info(ctx) : -1;
        EdgeBuffer<R> edges;
        game.expand(ctx, edges);
        for (std::size_t a = 0; a < edges.size(); ++a) {
            const Ctx child = game.child(ctx, static_cast<int>(a), edges[a], actor, info);
            if (actor == seat)
                q[static_cast<std::size_t>(info) * w + a] += (1. - 2. * seat) * ctx.chance * rival * value(value, child);
            const double factor = actor >= 0 && actor != seat ? p[static_cast<std::size_t>(info) * w + a] : 1.;
            self(self, child, rival * factor);
        }
    };
    walk(walk, game.root(), 1.);
    return q;
}

}  // namespace negamix::search
