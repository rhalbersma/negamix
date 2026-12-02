// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace negamix {

using BeliefFactors = std::array<double, 6>;
using ActionLikelihood = std::array<double, 3>;

// Absolute rank factors, excluding chance. The observation's deck compatibility
// supplies chance when the NNUE reconstructs its joint posterior.
struct ExactPathBelief {
    explicit ExactPathBelief(BeliefFactors root) : factors(root) {}

    void update(int seat, const ActionLikelihood& likelihood) {
        for (int k = 0; k < 3; ++k) factors[3*seat+k] *= likelihood[k];
    }

    BeliefFactors decode() const { return factors; }

    BeliefFactors factors;
};

// Per seat, store one support mask and anchor rank, plus two unsigned log
// distances from the largest surviving factor. Structural zeros are exact.
template<class UInt, int FractionBits>
struct LogPathBelief {
    static constexpr int scale = 1 << FractionBits;
    static constexpr double absent = -std::numeric_limits<double>::infinity();

    explicit LogPathBelief(const BeliefFactors& root) {
        for (int seat = 0; seat < 2; ++seat) {
            ActionLikelihood logs;
            for (int k = 0; k < 3; ++k) logs[k] = logarithm(root[3*seat+k]);
            encode(seat, logs);
        }
    }

    void update(int seat, const ActionLikelihood& likelihood) {
        auto logs = log_factors(seat);
        for (int k = 0; k < 3; ++k) logs[k] += logarithm(likelihood[k]);
        encode(seat, logs);
    }

    BeliefFactors decode() const {
        BeliefFactors factors;
        for (int seat = 0; seat < 2; ++seat) {
            const auto logs = log_factors(seat);
            for (int k = 0; k < 3; ++k) factors[3*seat+k] = std::exp(logs[k]);
        }
        return factors;
    }

private:
    static double logarithm(double x) { return x > 0. ? std::log(x) : absent; }

    ActionLikelihood log_factors(int seat) const {
        const auto mask = masks[seat];
        const int anchor = mask >> 3;
        ActionLikelihood logs;
        for (int k = 0, i = 2*seat; k < 3; ++k) {
            if (k == anchor) {
                logs[k] = (mask & (1 << k)) ? 0. : absent;
            } else {
                logs[k] = (mask & (1 << k)) ? -static_cast<double>(distance[i])/scale : absent;
                ++i;
            }
        }
        return logs;
    }

    void encode(int seat, const ActionLikelihood& logs) {
        const int anchor = static_cast<int>(std::max_element(logs.begin(), logs.end()) - logs.begin());
        std::uint8_t mask = static_cast<std::uint8_t>(anchor << 3);
        for (int k = 0, i = 2*seat; k < 3; ++k) {
            const bool valid = std::isfinite(logs[k]);
            if (valid) mask = static_cast<std::uint8_t>(mask | (1 << k));
            if (k != anchor) {
                const double units = valid ? std::round((logs[anchor]-logs[k])*scale) : 0.;
                distance[i++] = static_cast<UInt>(std::min(units, static_cast<double>(std::numeric_limits<UInt>::max())));
            }
        }
        masks[seat] = mask;
    }

    std::array<UInt, 4> distance{};
    std::array<std::uint8_t, 2> masks{};
};

using FinePathBelief = LogPathBelief<std::uint16_t, 8>;
using CoarsePathBelief = LogPathBelief<std::uint8_t, 3>;

static_assert(sizeof(ExactPathBelief) == 48);
static_assert(sizeof(FinePathBelief) == 10);
static_assert(sizeof(CoarsePathBelief) == 6);

} // namespace negamix
