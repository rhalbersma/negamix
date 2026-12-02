// SPDX-License-Identifier: BSL-1.0
// Boundary evaluation: the customization point where a traversal stops expanding.
//
// `TerminalPayoff` stops at terminal histories and returns the player-0 payoff in payoff units
// (Python: state.payoff / rules.units). A depth-limited search later supplies an evaluator that
// also stops at non-terminal boundary contexts (e.g. a public-state depth or a leaf set) and
// returns a value-network estimate. A native incremental NNUE evaluator would keep its
// accumulator in the traversal frame and update it in `enter`/`leave` hooks; none is needed for
// exhaustive CFR.
#pragma once

#include <concepts>

#include "implicit_game.hpp"

namespace negamix {

template <class E, class Game>
concept BoundaryEvaluator = requires(const E& e, const Game& game, const typename Game::Ctx& ctx) {
    { e.stops(game, ctx) } -> std::convertible_to<bool>;
    { e.value(game, ctx) } -> std::convertible_to<double>;
};

struct TerminalPayoff {
    template <class Game>
    static bool stops(const Game&, const typename Game::Ctx& ctx) noexcept {
        return Game::Rules::actor(ctx.state) == terminal_actor;
    }
    template <class Game>
    static double value(const Game& game, const typename Game::Ctx& ctx) noexcept {
        return Game::Rules::payoff(ctx.state) / game.rules().units();
    }
};

}  // namespace negamix
