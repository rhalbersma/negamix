// SPDX-License-Identifier: BSL-1.0
// Extension game rules: LeducRanks<3> reproduces the pinned games::Leduc (structure exactly, chance and values to
// 1e-15, in Python); LeducRanks<13> has the LP13 dimensions and a normalized deal. Procedural/materialized parity and
// chart identity are tested in training/test_ext_games.py.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <negamix/negamix.hpp>
#include <negamix_ext/games/leduc_ranks.hpp>
#include <negamix_ext/games/mia_turn.hpp>

using namespace negamix;

static int failures = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                           \
        }                                                                         \
    } while (0)

int main() {
    ImplicitGame<games::Leduc> leduc{games::Leduc()};
    ImplicitGame<ext::games::LeducRanks<3>> three{ext::games::LeducRanks<3>()};
    CHECK(leduc.rows() == three.rows());
    CHECK(leduc.groups() == three.groups());
    CHECK(leduc.counts() == three.counts());
    CHECK(leduc.seats() == three.seats());
    CHECK(leduc.parents() == three.parents());
    CHECK(leduc.public_paths() == three.public_paths());
    CHECK(leduc.occurrences() == three.occurrences());

    ImplicitGame<ext::games::LeducRanks<13>> lp13{ext::games::LeducRanks<13>()};
    CHECK(lp13.rows() == 5148);
    CHECK(lp13.observations() == 396);
    CHECK(lp13.channels() == 13);
    double total = 0.;
    for (int x = 0; x < 13; ++x)
        for (int y = 0; y < 13; ++y) total += lp13.rules().prior(x, y);
    CHECK(std::abs(total - 1.) < 1e-14);
    std::printf("lp13: %zu rows, %d observations, %llu histories\n", lp13.rows(), lp13.observations(),
                static_cast<unsigned long long>(lp13.histories()));
    // Mia: the opening turn (no claim yet, three throws) as a perfect-recall extensive-form game
    ImplicitGame<ext::games::MiaTurn> mia{ext::games::MiaTurn(-1, 3, std::vector<double>(3 * 21, 0.))};
    CHECK(mia.rows() == 21 + 441 + 9261 + 3 * 21);
    CHECK(mia.observations() == 3 + 3 * 21);
    double roll = 0.;
    for (int x = 0; x < ext::games::MiaTurn::ranks; ++x) roll += mia.rules().probability(x);
    CHECK(std::abs(roll - 1.) < 1e-15);
    CHECK(mia.rules().challenge(20, 20) == 1. && mia.rules().challenge(19, 20) == -1.);
    CHECK(mia.rules().challenge(5, 5) == .5 && mia.rules().challenge(4, 5) == -.5);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
