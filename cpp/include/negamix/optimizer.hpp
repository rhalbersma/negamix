// SPDX-License-Identifier: BSL-1.0
// Strategic optimizer (training/cfr_optimizer.py): CFR+, DCFR, DCFR+ and predictive DCFR+
// regret updates with realization averaging, predictive innovations and optimizer clocks.
//
// Strategic-state storage is independent of traversal: the optimizer reads and writes four
// row-major float64 arrays [rows x width] (current policy p, regrets r, average numerator,
// innovation) through a non-owning view, so the arrays may live in NumPy (Python writes a
// neural proposal into p between batches, exactly as the closed loop does) or in an owning
// `StrategicTable`.
#pragma once

#include <cstddef>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <variant>
#include <vector>

#include "numeric.hpp"

namespace negamix {

struct StrategyView {
    double* current;
    double* regret;
    double* average;
    double* innovation;
    std::size_t rows;
    std::size_t width;
};

class StrategicTable {
public:
    StrategicTable(std::size_t rows, std::size_t width)
        : rows_(rows), width_(width), data_(4 * rows * width, 0.) {}

    // cfr_optimizer.state_from(policy(zeros), regret_mass): uniform current policy.
    static StrategicTable uniform(std::span<const std::int64_t> counts, std::size_t width, double regret_mass = 0.) {
        StrategicTable t(counts.size(), width);
        std::vector<double> zeros(counts.size() * width, 0.);
        normalize_policy(zeros.data(), t.view().current, counts.data(), counts.size(), width);
        for (std::size_t k = 0; k < counts.size() * width; ++k) t.view().regret[k] = regret_mass * t.view().current[k];
        return t;
    }

    StrategyView view() noexcept {
        const std::size_t n = rows_ * width_;
        return {data_.data(), data_.data() + n, data_.data() + 2 * n, data_.data() + 3 * n, rows_, width_};
    }
    std::size_t bytes() const noexcept { return data_.size() * sizeof(double); }

private:
    std::size_t rows_, width_;
    std::vector<double> data_;
};

// Schedules as compile-time policies; parameters as in cfr_optimizer.SCHEDULES.
template <int Kind>
struct Schedule {
    static constexpr int kind = Kind;  // 0 CFR+, 1 DCFR, 2 DCFR+, 3 predictive DCFR+
    double alpha;
    double beta;
    std::int64_t gamma;
    double damping = 1.;
};
using CfrPlus = Schedule<0>;
using Dcfr = Schedule<1>;
using DcfrPlus = Schedule<2>;
using PredictiveDcfrPlus = Schedule<3>;
using HalfPredictiveDcfrPlus = Schedule<4>;
using AnySchedule = std::variant<CfrPlus, Dcfr, DcfrPlus, PredictiveDcfrPlus, HalfPredictiveDcfrPlus>;

inline AnySchedule schedule_named(std::string_view name) {
    if (name == "cfr+") return CfrPlus{0., 0., 1};
    if (name == "dcfr") return Dcfr{1.5, 0., 2};
    if (name == "dcfr+") return DcfrPlus{1.5, 0., 4};
    if (name == "pdcfr+") return PredictiveDcfrPlus{2.3, 0., 5};
    if (name == "h-pdcfr+") return HalfPredictiveDcfrPlus{2.3, 0., 5};
    if (name == "dcfr+-reference-code") return DcfrPlus{1.5, 0., 4, 1.5};
    throw std::invalid_argument("unknown schedule");
}

// cfr_optimizer.discount
inline double discount(std::int64_t previous, double exponent, double damping) noexcept {
    if (previous <= 0) return 0.;
    const double power = std::pow(static_cast<double>(previous), exponent);
    return power / (power + damping);
}

// cfr_optimizer.apply_seat: update the rows of `seat` from counterfactual action values `q`
// and realization-weighted policy `weighted` ([rows x width] each).
template <int Kind>
void apply_seat(const StrategyView& s, const double* q, const double* weighted,
                std::span<const std::int64_t> counts, std::span<const std::int64_t> seats, int seat,
                const Schedule<Kind>& schedule, std::int64_t rt, std::int64_t at) noexcept {
    const double fade = int_power((static_cast<double>(at) - 1.) / static_cast<double>(at), schedule.gamma);
    const double previous_positive = Kind == 0 ? 1. : discount(rt - 1, schedule.alpha, schedule.damping);
    const double previous_negative = Kind == 1 ? discount(rt - 1, schedule.beta, 1.) : previous_positive;
    const double predicted_fade = Kind >= 3 ? discount(rt, schedule.alpha, schedule.damping) : 1.;
    const std::size_t w = s.width;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        if (seats[i] != seat) continue;
        const auto n = static_cast<std::size_t>(counts[i]);
        double* p = s.current + i * w;
        double* r = s.regret + i * w;
        double* average = s.average + i * w;
        double* innovation = s.innovation + i * w;
        const double* qi = q + i * w;
        const double* wi = weighted + i * w;
        double baseline = 0.;
        for (std::size_t a = 0; a < n; ++a) {
            baseline += p[a] * qi[a];
            average[a] = fade * average[a] + wi[a];
        }
        double mass = 0.;
        for (std::size_t a = 0; a < n; ++a) {
            const double gain = qi[a] - baseline;
            innovation[a] = gain;
            const double factor = r[a] >= 0. ? previous_positive : previous_negative;
            double running = factor * r[a] + gain;
            r[a] = Kind == 1 ? running : numba_max(0., running);
            if constexpr (Kind == 3) running = predicted_fade * r[a] + gain;
            if constexpr (Kind == 4) running = predicted_fade * r[a] + (0.5 * predicted_fade) * gain;
            p[a] = numba_max(0., running);
            mass += p[a];
        }
        for (std::size_t a = 0; a < n; ++a) p[a] = mass > 0. ? p[a] / mass : 1. / static_cast<double>(n);
    }
}

}  // namespace negamix
