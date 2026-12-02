// SPDX-License-Identifier: BSL-1.0
#include "check.hpp"
#include "negamix/mia.hpp"

int main() {
    namespace mia = negamix::mia;
    std::array<double,21> chance{2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,2};
    for (double& probability : chance) probability /= 36.;
    std::array<double,21> contest;
    contest.fill(-1.);
    contest.back() = 1.;
    const std::array<double,3> continuation{0.,0.,0.};
    const std::array<double,3> challenge{1.,1.,1.};
    const mia::Turn last_claim{3, 1, contest, continuation, chance};
    std::vector<double> sender(last_claim.roller_size(), 0.);
    for (std::size_t j = 0; j < last_claim.throws; ++j) {
        for (std::size_t t = 0; t < mia::types; ++t) {
            const bool reroll = j+1 < last_claim.throws && t+1 < mia::types;
            sender[last_claim.x(j, t, static_cast<std::size_t>(reroll))] = 1.;
        }
    }
    const double value = 1. - 2. * std::pow(17./18., 3);
    CHECK(std::abs(mia::best_sender(last_claim, challenge) - value) < 1e-14);
    CHECK(std::abs(mia::best_receiver(last_claim, sender) - value) < 1e-14);
}
