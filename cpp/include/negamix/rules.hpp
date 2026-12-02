// SPDX-License-Identifier: BSL-1.0
// Game rules: the only game-specific customization point of the library.
//
// A rules type is a stateless (or constant) value describing successor generation over a
// trivially copyable `State` value. It never stores histories. The traversal engines
// (procedural recursion, materialized arrays, best response, belief targets) are written
// once against the `GameRules` concept and instantiated per rules type at compile time.
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "static_vector.hpp"

namespace negamix {

inline constexpr int chance_actor = -2;
inline constexpr int terminal_actor = -1;
inline constexpr int no_symbol = -1;

// One outgoing edge. `probability` is the conditional chance probability at chance nodes and
// exactly 1 at decision nodes (as in the Python rules). `symbol` is the public observation
// appended to the public sequence by this edge, or `no_symbol` if the edge is private
// (a private deal, a hidden simultaneous move, a terminal reached by a doubt).
template <class State>
struct Edge {
    double probability;
    State state;
    int symbol;
};

template <class R>
using EdgeBuffer = static_vector<Edge<typename R::State>, R::max_edges>;

// Customization point of a game.
//   actor(s):            >= 0 seat to move, chance_actor, or terminal_actor
//   payoff(s):           player-0 terminal utility in raw rule units (divided by units())
//   channel(s, seat):    private channel of `seat` (second component of the information key)
//   expand(s, out, pub): append all successors in action-slot order; with pub == true only the
//                        public successors, one per distinct public outcome (public discovery)
//   symbols():           public symbols are 0 .. symbols()-1
//   channels():          private channels are 0 .. channels()-1
//   path_radix():        radix of the history path identity (as negamix_implicit.ImplicitGame)
template <class R>
concept GameRules = requires(const R& rules, const typename R::State& state, EdgeBuffer<R>& out,
                             int seat, bool public_only) {
    typename R::State;
    requires std::is_trivially_copyable_v<typename R::State>;
    { R::max_edges } -> std::convertible_to<std::size_t>;
    { rules.root() } -> std::same_as<typename R::State>;
    { R::actor(state) } -> std::convertible_to<int>;
    { R::payoff(state) } -> std::convertible_to<double>;
    { R::channel(state, seat) } -> std::convertible_to<int>;
    { rules.units() } -> std::convertible_to<double>;
    { rules.symbols() } -> std::convertible_to<int>;
    { rules.channels() } -> std::convertible_to<int>;
    { rules.path_radix() } -> std::convertible_to<std::uint64_t>;
    { rules.expand(state, out, public_only) } -> std::same_as<void>;
};

// Optional: rules that label public decision states themselves (Python `rules.observation`).
// Otherwise observations are numbered in public depth-first discovery order.
template <class R>
concept LabeledRules = GameRules<R> && requires(const R& rules, const typename R::State& state,
                                                std::span<const int> public_sequence) {
    { rules.observation(state, public_sequence) } -> std::convertible_to<int>;
};

// How public beliefs over private types are represented (belief_bootstrap_game / ld6_benchmark).
enum class BeliefModel {
    matrix,    // no private information: one type per seat, root-weighted expectations
    joint,     // card removal: dense joint posterior over (type0, type1)
    factored,  // independent private chance: product posterior b0 (x) b1
};

// Optional belief traits, with defaults for card games.
template <class R>
constexpr BeliefModel belief_model() {
    if constexpr (requires { R::belief; }) return R::belief;
    else return BeliefModel::joint;
}

template <class R>
int belief_channels(const R& rules) {
    if constexpr (requires { rules.belief_channels(); }) return rules.belief_channels();
    else return rules.channels();
}

// Number of private digits a seat holds (types grow by appending a base-`type_radix` digit).
template <class R>
int private_length([[maybe_unused]] const R& rules, const typename R::State& state, int seat) {
    if constexpr (requires { R::private_length(state, seat); }) return R::private_length(state, seat);
    else return 1;
}

template <class R>
int type_radix(const R& rules) {
    if constexpr (requires { rules.type_radix(); }) return rules.type_radix();
    else return 1;
}

}  // namespace negamix
