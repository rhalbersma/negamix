// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace negamix::mia {

inline constexpr std::size_t types = 21;
using Policy = std::span<const double>;

struct Turn {
    std::size_t throws, claims;
    Policy contest, continuation, chance;

    std::size_t x(std::size_t j, std::size_t t, std::size_t a) const {
        return (j * types + t) * (claims + 1) + a;
    }
    std::size_t signal(std::size_t j, std::size_t m) const { return j * claims + m; }
    std::size_t roller_size() const { return throws * types * (claims + 1); }
    std::size_t receiver_size() const { return throws * claims * 2; }
};

inline void roller_values(const Turn& turn, Policy sender, Policy defender, std::span<double> q) {
    double next = 0.;
    std::ranges::fill(q, 0.);
    for (std::size_t j = turn.throws; j-- > 0;) {
        double value = 0.;
        for (std::size_t t = 0; t < types; ++t) {
            double own = 0.;
            for (std::size_t m = 0; m < turn.claims; ++m) {
                const auto signal = turn.signal(j, m);
                const auto index = turn.x(j, t, m);
                const double challenge = defender[2 * signal];
                q[index] = challenge * turn.contest[t * turn.claims + m]
                         + (1.-challenge) * turn.continuation[signal];
                own += sender[index] * q[index];
            }
            if (j+1 < turn.throws) {
                const auto reroll = turn.x(j, t, turn.claims);
                q[reroll] = next;
                own += sender[reroll] * next;
            }
            value += turn.chance[t] * own;
        }
        next = value;
    }
}

inline void occupation(const Turn& turn, Policy sender, std::span<double> flux,
                       std::span<double> challenged, std::span<double> mass) {
    std::ranges::fill(challenged, 0.);
    std::ranges::fill(mass, 0.);
    double carry = 1.;
    for (std::size_t j = 0; j < turn.throws; ++j) {
        double later = 0.;
        for (std::size_t t = 0; t < types; ++t) {
            const double reach = turn.chance[t] * carry;
            for (std::size_t m = 0; m < turn.claims; ++m) {
                const auto index = turn.x(j, t, m);
                const auto signal = turn.signal(j, m);
                flux[index] = reach * sender[index];
                mass[signal] += flux[index];
                challenged[signal] += flux[index] * turn.contest[t * turn.claims + m];
            }
            const auto reroll = turn.x(j, t, turn.claims);
            flux[reroll] = reach * sender[reroll];
            later += flux[reroll];
        }
        carry = later;
    }
}

inline void receiver_values(const Turn& turn, Policy challenged, Policy mass, std::span<double> q) {
    for (std::size_t i = 0; i < mass.size(); ++i) {
        q[2*i] = -challenged[i];
        q[2*i+1] = -mass[i] * turn.continuation[i];
    }
}

inline std::size_t legal(const Turn& turn, bool roller, std::size_t row) {
    if (roller) return turn.claims + static_cast<std::size_t>(row / types + 1 < turn.throws);
    return row % turn.claims == turn.claims-1 ? 1 : 2;
}

inline void center(const Turn& turn, bool roller, Policy q, Policy p, std::span<double> gain) {
    const std::size_t width = roller ? turn.claims+1 : 2;
    std::ranges::fill(gain, 0.);
    for (std::size_t i = 0; i < q.size(); i += width) {
        const auto count = legal(turn, roller, i/width);
        double baseline = 0.;
        for (std::size_t a = 0; a < count; ++a) baseline += p[i+a] * (q[i+a] - q[i]);
        for (std::size_t a = 0; a < count; ++a) gain[i+a] = q[i+a] - q[i] - baseline;
    }
}

inline double protection_multiplier(Policy regret, Policy gain, double discount) {
    const auto score = [&](double lam) {
        double total = 0.;
        for (std::size_t i = 0; i < gain.size(); ++i)
            total += gain[i] * std::max(0., discount * regret[i] + lam * gain[i]);
        return total;
    };
    if (score(1.) >= 0.) return 1.;
    double lo = 1., hi = 2.;
    for (int i = 0; i < 80 && score(hi) < 0.; ++i) hi *= 2.;
    for (int i = 0; i < 54; ++i) {
        const double mid = (lo + hi) / 2.;
        if (score(mid) >= 0.) hi = mid;
        else lo = mid;
    }
    return hi;
}

inline void predict(const Turn& turn, bool roller, Policy old, Policy regret, Policy gain,
                    double discount, double multiplier, bool fallback, std::span<double> out) {
    const std::size_t width = roller ? turn.claims+1 : 2;
    std::ranges::fill(out, 0.);
    for (std::size_t i = 0; i < out.size(); i += width) {
        const auto count = legal(turn, roller, i/width);
        const double weight = fallback ? protection_multiplier(regret.subspan(i, count),
                                                               gain.subspan(i, count), discount) : multiplier;
        double total = 0.;
        for (std::size_t a = 0; a < count; ++a) {
            out[i+a] = std::max(0., discount * regret[i+a] + weight * gain[i+a]);
            total += out[i+a];
        }
        for (std::size_t a = 0; a < count; ++a)
            out[i+a] = total > 0. ? out[i+a] / total : (fallback ? old[i+a] : 1. / static_cast<double>(count));
    }
}

struct Ledger {
    double account{};
    std::array<std::uint64_t,3> choices{};
    std::uint64_t clamps{};
    double max_deficit{};
};

inline Ledger advance(const Turn& turn, const std::array<std::span<double>,6>& state,
                      std::int64_t begin, std::int64_t end, int mode, Ledger ledger) {
    auto [x, y, rx, ry, ax, ay] = state;
    std::vector<double> qx(x.size()), gx(x.size()), proposal(x.size()), flux(x.size());
    std::vector<double> qy(y.size()), gy(y.size()), next_receiver(y.size());
    std::vector<double> challenged(y.size()/2), mass(y.size()/2);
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
        // Preserve the integer-power multiplication order of the reference.
        // An ulp in the average can change later autonomous child game values.
        const double ratio = (t-1.) / t;
        const double square = ratio * ratio;
        const double fourth = square * square;
        const double fade = gamma == 1 ? ratio : (gamma == 4 ? fourth : fourth * ratio);
        occupation(turn, x, flux, challenged, mass);
        for (std::size_t i = 0; i < x.size(); ++i) ax[i] = fade * ax[i] + flux[i];
        for (std::size_t i = 0; i < y.size(); ++i) ay[i] = fade * ay[i] + y[i];
        roller_values(turn, x, y, qx);
        center(turn, true, qx, x, gx);
        for (std::size_t i = 0; i < x.size(); ++i) rx[i] = std::max(0., factor * rx[i] + gx[i]);
        for (int attempt = 0; attempt < (guarded ? 3 : 1); ++attempt) {
            const bool fallback = attempt == 2;
            const bool half = attempt == 0 ? half_first : !half_first;
            const double lambda = mode < 2 ? 0. : (half ? discount / 2. : 1.);
            predict(turn, true, x, rx, gx, discount, lambda, fallback, proposal);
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
        for (std::size_t i = 0; i < y.size(); ++i) ry[i] = std::max(0., factor * ry[i] + gy[i]);
        const double lambda = mode < 2 ? 0. : (half_first ? discount / 2. : 1.);
        predict(turn, false, y, ry, gy, discount, lambda, false, next_receiver);
        std::ranges::copy(next_receiver, y.begin());
    }
    return ledger;
}

inline double best_sender(const Turn& turn, Policy defender) {
    double next = 0.;
    for (std::size_t j = turn.throws; j-- > 0;) {
        double value = 0.;
        for (std::size_t t = 0; t < types; ++t) {
            double best = j+1 < turn.throws ? next : -std::numeric_limits<double>::infinity();
            for (std::size_t m = 0; m < turn.claims; ++m) {
                const auto signal = turn.signal(j, m);
                const double challenge = defender[signal];
                best = std::max(best, challenge * turn.contest[t * turn.claims + m]
                                      + (1.-challenge) * turn.continuation[signal]);
            }
            value += turn.chance[t] * best;
        }
        next = value;
    }
    return next;
}

inline double best_receiver(const Turn& turn, Policy sender) {
    std::vector<double> flux(sender.size()), challenged(turn.receiver_size()/2), mass(challenged.size());
    occupation(turn, sender, flux, challenged, mass);
    double value = 0.;
    for (std::size_t i = 0; i < mass.size(); ++i)
        value += i % turn.claims == turn.claims-1 ? challenged[i] :
                 std::min(challenged[i], mass[i] * turn.continuation[i]);
    return value;
}

} // namespace negamix::mia
