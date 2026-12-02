// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <array>
#include <span>

#include "boundary.hpp"

namespace negamix {

using SeatPair = std::array<double, 2>;

// Public boundary values are type-conditional and can be non-zero-sum off path.
// Absolute chance belongs to the context; entry supplies both realization reaches.
template <class E, class Game>
concept PublicBoundaryEvaluator = requires(const E& e, const Game& game, const typename Game::Ctx& c) {
    { e.stops(game, c) } -> std::convertible_to<bool>;
    { e.values(game, c) } -> std::same_as<SeatPair>;
};

template <GameRules R, class Boundary>
    requires PublicBoundaryEvaluator<Boundary, ImplicitGame<R>>
class PublicFrontier {
public:
    using Game = ImplicitGame<R>;
    using Ctx = typename Game::Ctx;

    PublicFrontier(const Game& game, const Boundary& boundary, const double* policy)
        : game_(game), boundary_(boundary), policy_(policy) {}

    template <class Observe>
    void forward(const Ctx& ctx, SeatPair reach, Observe& observe) const {
        const int actor = R::actor(ctx.state);
        const auto info = actor >= 0 ? game_.info(ctx) : -1;
        const bool stop = boundary_.stops(game_, ctx);
        observe(ctx, reach, actor, info, stop);
        if (stop) return;
        EdgeBuffer<R> edges;
        game_.expand(ctx, edges);
        for (std::size_t a = 0; a < edges.size(); ++a) {
            const auto child = game_.child(ctx, static_cast<int>(a), edges[a], actor, info);
            forward(child, next_reach(reach, actor, info, a), observe);
        }
    }

    template <class Observe>
    void forward_belief(const Ctx& ctx, SeatPair reach, SeatPair belief, Observe& observe) const {
        const int actor = R::actor(ctx.state);
        const auto info = actor >= 0 ? game_.info(ctx) : -1;
        const bool stop = boundary_.stops(game_, ctx);
        observe(ctx, reach, belief, actor, info, stop);
        if (stop) return;
        EdgeBuffer<R> edges;
        game_.expand(ctx, edges);
        for (std::size_t a = 0; a < edges.size(); ++a) {
            const auto child = game_.child(ctx, static_cast<int>(a), edges[a], actor, info);
            forward_belief(child, next_reach(reach, actor, info, a),
                           next_reach(belief, actor, info, a), observe);
        }
    }

    template <class Observe>
    SeatPair backward(const Ctx& ctx, SeatPair reach, std::span<double> q,
                      std::span<double> mass, Observe& observe) const {
        SeatPair result{};
        const int actor = R::actor(ctx.state);
        if (boundary_.stops(game_, ctx)) {
            result = boundary_.values(game_, ctx);
        } else {
            const auto info = actor >= 0 ? game_.info(ctx) : -1;
            EdgeBuffer<R> edges;
            game_.expand(ctx, edges);
            std::array<SeatPair, R::max_edges> values;
            std::array<double, R::max_edges> probs;
            for (std::size_t a = edges.size(); a-- > 0;) {
                const auto child = game_.child(ctx, static_cast<int>(a), edges[a], actor, info);
                probs[a] = actor < 0 ? child.chance / ctx.chance : policy_[slot(info, a)];
                values[a] = backward(child, next_reach(reach, actor, info, a), q, mass, observe);
            }
            const double factor = actor >= 0 ? ctx.chance * reach[1 - actor] : 0.;
            if (actor >= 0) mass[info] += factor;
            for (std::size_t a = 0; a < edges.size(); ++a) {
                if (actor >= 0) q[slot(info, a)] += factor * values[a][actor];
                for (int s = 0; s < 2; ++s) result[s] += probs[a] * values[a][s];
            }
        }
        observe(ctx, reach, actor, result);
        return result;
    }

private:
    std::size_t slot(std::int32_t info, std::size_t action) const {
        return static_cast<std::size_t>(info) * static_cast<std::size_t>(game_.width()) + action;
    }

    SeatPair next_reach(SeatPair reach, int actor, std::int32_t info, std::size_t action) const {
        if (actor >= 0) reach[actor] *= policy_[slot(info, action)];
        return reach;
    }

    const Game& game_;
    const Boundary& boundary_;
    const double* policy_;
};

}  // namespace negamix
