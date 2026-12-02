// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <algorithm>
#include <cmath>
#include <span>

namespace negamix {

// PR #8 benchmark controls converted from chips to BB, preserving eta*alpha.
struct SoGMmd {
    double eta = .2, alpha = .5, gamma = .05;
};

// The backing traversal supplies absolute action CFVs and opponent/chance reach.
// Subtract a common action offset before the step, then keep zero-mean logits.
inline void mmd_row(SoGMmd cfg, std::span<const double> q, double mass,
                    std::span<double> z, std::span<double> magnet, std::span<double> policy) {
    const auto n = q.size();
    double force_sum = 0.;
    for (double value : q) force_sum += value;
    const double mean = force_sum/static_cast<double>(n);
    const double coupling = cfg.eta*cfg.alpha;
    double zsum = 0., msum = 0.;
    for (std::size_t k = 0; k < n; ++k) {
        const double g = mass > 0. ? (q[k]-mean)/mass : 0.;
        z[k] = (z[k]+cfg.eta*g+coupling*magnet[k])/(1.+coupling);
        magnet[k] = (1.-cfg.gamma)*magnet[k]+cfg.gamma*z[k];
        zsum += z[k];
        msum += magnet[k];
    }
    for (std::size_t k = 0; k < n; ++k) {
        z[k] -= zsum/static_cast<double>(n);
        magnet[k] -= msum/static_cast<double>(n);
    }
    const double maximum = *std::max_element(z.begin(), z.end());
    double total = 0.;
    for (std::size_t k = 0; k < n; ++k) {
        policy[k] = std::exp(z[k]-maximum);
        total += policy[k];
    }
    for (auto& p : policy) p /= total;
}

} // namespace negamix
