// SPDX-License-Identifier: BSL-1.0
// Structural counts of the seven games (LD6: docs/ld6-four-quadrant.md reference counts).
#include <string_view>

#include "check.hpp"
#include "negamix/negamix.hpp"

int main() {
    struct Expect {
        std::string_view name;
        std::uint64_t histories;
        std::size_t rows;
        int width;
    };
    const Expect expected[] = {{"pennies", 7, 2, 2},  {"rps", 13, 2, 3},      {"perturbed", 13, 2, 3},
                               {"kuhn", 55, 12, 2},   {"kuhn13", 1405, 52, 2}, {"leduc", 1936, 288, 3},
                               {"ld6", 352945, 3240, 6}};
    for (const auto& e : expected) {
        std::visit(
            [&](const auto& rules) {
                negamix::ImplicitGame game(rules);
                std::printf("%-10s histories %8llu rows %5zu width %d observations %d depth %d\n", e.name.data(),
                            static_cast<unsigned long long>(game.histories()), game.rows(), game.width(),
                            game.observations(), game.max_depth());
                CHECK(game.histories() == e.histories);
                CHECK(game.rows() == e.rows);
                CHECK(game.width() == e.width);
            },
            negamix::rules_named(e.name));
    }
    // LD6 reference node counts: 16,807 rolls, 117,648 terminals, 2,292 / 948 infosets per seat.
    negamix::ImplicitGame ld6(negamix::games::LD6{});
    CHECK(ld6.terminal_histories() == 117648);
    CHECK(ld6.histories() - ld6.terminal_histories() - ld6.decision_histories() == 16807);
    std::size_t seat0 = 0;
    for (auto s : ld6.seats()) seat0 += s == 0;
    CHECK(seat0 == 2292 && ld6.rows() - seat0 == 948);
    CHECK(ld6.observations() == 95);
    return 0;
}
