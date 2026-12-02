// SPDX-License-Identifier: BSL-1.0
// Construction of the seven benchmark games by name. Dispatch happens once, at this boundary,
// through std::variant; every traversal below it is statically typed.
#pragma once

#include <stdexcept>
#include <string_view>
#include <variant>

#include "games/kuhn.hpp"
#include "games/ld6.hpp"
#include "games/leduc.hpp"
#include "games/matrix.hpp"

namespace negamix {

using AnyRules = std::variant<games::Matrix, games::Kuhn, games::Leduc, games::LD6>;

inline constexpr std::string_view game_names[] = {"pennies", "rps", "perturbed", "kuhn", "kuhn13", "leduc", "ld6"};

inline AnyRules rules_named(std::string_view name) {
    if (name == "pennies" || name == "rps" || name == "perturbed" ||
        name == "pennies-biased" || name == "rps-biased") return games::Matrix(name);
    if (name == "kuhn") return games::Kuhn(3);
    if (name == "kuhn13") return games::Kuhn(13);
    if (name == "leduc") return games::Leduc();
    if (name == "ld6") return games::LD6();
    throw std::invalid_argument("unknown game");
}

}  // namespace negamix
