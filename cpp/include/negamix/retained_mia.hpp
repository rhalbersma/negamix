// SPDX-License-Identifier: BSL-1.0
// Brown-style negative-regret retention for the Mia occupation-flow optimizer (mia.hpp), a
// representation change only (S10d'.1). `rx` and `ry` hold the signed retained regret R~ instead
// of the clipped Q; the roller's and the receiver's predictions, the guard (modes 4 and 5) and
// its monotone fallback receive [R~]_+ through the control's unchanged `predict`.
//
// Modes are mia::advance's: 0 CFR+, 1 DCFR+, 2 PDCFR+, 3 half-PDCFR+, 4 guarded PDCFR+ (b),
// 5 guarded half-first PDCFR+ (bh). The loop below is mia::advance with the two regret updates
// replaced by C5 Theorem 1 and the predictor fed positive parts; nothing else differs.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "mia.hpp"
#include "retained_optimizer.hpp"

namespace negamix::mia {

inline void positive_parts(std::span<const double> retained, std::span<double> out) noexcept {
    for (std::size_t i = 0; i < retained.size(); ++i) out[i] = negamix::positive_part(retained[i]);
}

inline Ledger advance_retained(const Turn& turn, const std::array<std::span<double>, 6>& state, std::int64_t begin,
                               std::int64_t end, int mode, Ledger ledger, Retention retention) {
    auto [x, y, rx, ry, ax, ay] = state;
    const double nu = retention.nu;
    std::vector<double> qx(x.size()), gx(x.size()), proposal(x.size()), flux(x.size());
    std::vector<double> qy(y.size()), gy(y.size()), next_receiver(y.size());
    std::vector<double> challenged(y.size()/2), mass(y.size()/2);
    // [R~]_+ for the predictor: transient scratch, the same size as the regret arrays.
    std::vector<double> px(x.size()), py(y.size());
    const double alpha = mode == 1 ? 1.5 : 2.3;
    const int gamma = mode == 0 ? 1 : (mode == 1 ? 4 : 5);
    const bool half_first = mode == 3 || mode == 5;
    const bool guarded = mode >= 4;
    for (auto clock = begin; clock < end; ++clock) {
        const double t = static_cast<double>(clock+1);
        const double before = std::pow(t-1., alpha);
        const double now = std::pow(t, alpha);
        const double factor = mode == 0 ? 1. : before / (1. + before);
        const double discount = mode >= 2 ? now / (1. + now) : 1.;
        const double ratio = (t-1.) / t;
        const double square = ratio * ratio;
        const double fourth = square * square;
        const double fade = gamma == 1 ? ratio : (gamma == 4 ? fourth : fourth * ratio);
        occupation(turn, x, flux, challenged, mass);
        for (std::size_t i = 0; i < x.size(); ++i) ax[i] = fade * ax[i] + flux[i];
        for (std::size_t i = 0; i < y.size(); ++i) ay[i] = fade * ay[i] + y[i];
        roller_values(turn, x, y, qx);
        center(turn, true, qx, x, gx);
        for (std::size_t i = 0; i < x.size(); ++i) rx[i] = negamix::retain(rx[i], gx[i], factor, nu);
        positive_parts(rx, px);
        for (int attempt = 0; attempt < (guarded ? 3 : 1); ++attempt) {
            const bool fallback = attempt == 2;
            const bool half = attempt == 0 ? half_first : !half_first;
            const double lambda = mode < 2 ? 0. : (half ? discount / 2. : 1.);
            predict(turn, true, x, px, gx, discount, lambda, fallback, proposal);
            occupation(turn, proposal, flux, challenged, mass);
            if (guarded) {
                double improvement = 0., magnitude = 0., q_scale = 0.;
                for (std::size_t i = 0; i < x.size(); ++i) {
                    const double product = flux[i] * gx[i];
                    improvement += product;
                    magnitude += std::abs(product);
                    q_scale += std::abs(qx[i]);
                }
                const double after = fade * ledger.account + improvement;
                if (after < 0. && !fallback) continue;
                if (after < 0.) {
                    const double tolerance = 64. * std::numeric_limits<double>::epsilon() * (magnitude + q_scale);
                    if (after < -tolerance) throw std::runtime_error("negative monotone Mia account");
                    ++ledger.clamps;
                    ledger.max_deficit = std::max(ledger.max_deficit, -after);
                }
                ledger.account = std::max(0., after);
                ++ledger.choices[fallback ? 2 : static_cast<std::size_t>(half)];
            }
            std::ranges::copy(proposal, x.begin());
            break;
        }
        receiver_values(turn, challenged, mass, qy);
        center(turn, false, qy, y, gy);
        for (std::size_t i = 0; i < y.size(); ++i) ry[i] = negamix::retain(ry[i], gy[i], factor, nu);
        positive_parts(ry, py);
        const double lambda = mode < 2 ? 0. : (half_first ? discount / 2. : 1.);
        predict(turn, false, y, py, gy, discount, lambda, false, next_receiver);
        std::ranges::copy(next_receiver, y.begin());
    }
    return ledger;
}

} // namespace negamix::mia
