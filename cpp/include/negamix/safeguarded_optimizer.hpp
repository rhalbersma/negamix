// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "optimizer.hpp"

namespace negamix {

enum class Prediction : std::size_t { full, half, monotone };

struct PredictionBudget {
    // All improvements and counters refer to completed rounds.
    double account = 0.;
    std::int64_t regret_clock = 0;
    std::int64_t average_clock = 0;
    std::array<std::uint64_t, 3> accepted{};
    int mode = 0;

    std::uint64_t rounds() const noexcept { return accepted[0] + accepted[1] + accepted[2]; }
};

struct PredictionScratch {
    std::vector<double> previous;
    std::vector<long double> exits;

    std::size_t bytes() const noexcept {
        return previous.capacity() * sizeof(double) + exits.capacity() * sizeof(long double);
    }
};

// On the monotone path, positive gains remain active for lambda >= 1.
// Negative gains leave at finite breakpoints. Scan the corresponding linear pieces.
inline long double monotone_multiplier(const double* r, const double* gain, std::size_t n,
                                       double discount_now, std::vector<long double>& exits,
                                       const double* multiplicity) {
    auto base = [&](std::size_t a) { return static_cast<long double>(discount_now * r[a]); };
    auto copies = [&](std::size_t a) { return multiplicity ? multiplicity[a] : 1.; };
    exits.clear();
    long double intercept = 0.L, slope = 0.L;
    for (std::size_t a = 0; a < n; ++a) {
        const long double g = gain[a];
        if (base(a) + g <= 0.L) continue;
        intercept += copies(a) * g * base(a);
        slope += copies(a) * g * g;
        if (g < 0.L) exits.push_back(-base(a) / g);
    }
    if (intercept + slope >= 0.L) return 1.L;
    std::sort(exits.begin(), exits.end());
    exits.push_back(std::numeric_limits<long double>::infinity());
    long double left = 1.L;
    for (const long double right : exits) {
        if (slope > 0.L) {
            const long double root = -intercept / slope;
            if (root <= right) return std::max(left, root);
        }
        if (!std::isfinite(right)) break;
        left = right;
        intercept = 0.L;
        slope = 0.L;
        for (std::size_t a = 0; a < n; ++a) {
            const long double g = gain[a];
            const bool active = g >= 0.L || -base(a) / g > left;
            if (!active) continue;
            intercept += copies(a) * g * base(a);
            slope += copies(a) * g * g;
        }
        if (intercept + slope * left >= 0.L) return left;
    }
    return left;
}

inline void predict_row(double* p, const double* previous, const double* r, const double* g,
                        std::size_t n, double discount_now, Prediction rule,
                        std::vector<long double>& exits, const double* multiplicity = nullptr) {
    double mass = 0.;
    if (rule == Prediction::monotone) {
        const long double lambda = monotone_multiplier(r, g, n, discount_now, exits, multiplicity);
        for (std::size_t a = 0; a < n; ++a) {
            const long double raw = static_cast<long double>(discount_now * r[a]) + lambda * g[a];
            p[a] = static_cast<double>(std::max(0.L, raw));
        }
    } else {
        const double lambda = rule == Prediction::half ? 0.5 * discount_now : 1.;
        for (std::size_t a = 0; a < n; ++a)
            p[a] = numba_max(0., discount_now * r[a] + lambda * g[a]);
    }
    double actions = 0.;
    for (std::size_t a = 0; a < n; ++a) {
        const double copies = multiplicity ? multiplicity[a] : 1.;
        p[a] *= copies;
        mass += p[a];
        actions += copies;
    }
    for (std::size_t a = 0; a < n; ++a) {
        if (mass > 0.) p[a] /= mass;
        else if (rule == Prediction::monotone) p[a] = previous[a];
        else p[a] = (multiplicity ? multiplicity[a] : 1.) / actions;
    }
}

struct Improvement {
    long double signed_value = 0.L;
    long double magnitude = 0.L;

    void add(double reach, double gain) noexcept {
        const long double term = static_cast<long double>(reach) * gain;
        signed_value += term;
        magnitude += std::abs(term);
    }
};

template <class Propose>
Prediction select_prediction(PredictionBudget& budget, bool half_first, double fade, Propose&& propose) {
    const std::array order{half_first ? Prediction::half : Prediction::full,
                           half_first ? Prediction::full : Prediction::half,
                           Prediction::monotone};
    const long double old = static_cast<long double>(fade) * budget.account;
    for (Prediction rule : order) {
        const Improvement change = propose(rule);
        const long double next = old + change.signed_value;
        if (next >= 0.L) {
            budget.account = static_cast<double>(next);
        } else if (rule == Prediction::monotone) {
            // The analytic fallback is monotone. Permit only cancellation at
            // the scale of the computed prediction dot products.
            const long double tolerance = 64.L * std::numeric_limits<double>::epsilon() * change.magnitude;
            if (next < -tolerance) throw std::runtime_error("negative monotone improvement account");
            budget.account = 0.;
        } else {
            continue;
        }
        ++budget.accepted[static_cast<std::size_t>(rule)];
        return rule;
    }
    throw std::logic_error("unreachable safeguard state");
}

template <class Sequence>
double sequence_weight(Sequence s, const double* weighted, std::size_t width) noexcept {
    return s.info < 0 ? 1. : weighted[static_cast<std::size_t>(s.info) * width +
                                      static_cast<std::size_t>(s.action)];
}

template <class Game, class Workspace>
void realization_from_sequences(const Game& game, const double* p, Workspace& work) {
    const auto width = static_cast<std::size_t>(game.width());
    // Perfect-recall parent sequences precede all dependent rows.
    for (std::size_t i = 0; i < game.rows(); ++i) {
        work.own[i] = sequence_weight(game.parents()[i], work.weighted.data(), width);
        for (std::size_t a = 0; a < width; ++a)
            work.weighted[i * width + a] = work.own[i] * p[i * width + a];
    }
}

struct PredictionWork {
    std::array<std::uint64_t, 3> attempts{};
    std::uint64_t candidate_reach_rows = 0;
    std::uint64_t candidate_policy_rows = 0;
    std::uint64_t strategic_rows = 0;
    std::uint64_t interventions = 0;
};

template <class Backend>
void advance_safeguarded(Backend& backend, const StrategyView& s, std::int64_t rounds,
                         bool half_first, PredictionBudget& budget, PredictionScratch& scratch,
                         PredictionWork* measured = nullptr) {
    const int mode = half_first ? 2 : 1;
    if (rounds < 0 || (budget.mode && budget.mode != mode) ||
        rounds > std::numeric_limits<std::int64_t>::max() - std::max(budget.regret_clock, budget.average_clock))
        throw std::invalid_argument("invalid safeguard duration or optimizer switch");
    if (rounds == 0) return;
    budget.mode = mode;
    const auto& game = backend.game();
    const auto& counts = game.counts();
    const auto& seats = game.seats();
    auto& work = backend.workspace();
    scratch.previous.resize(s.rows * s.width);
    scratch.exits.reserve(s.width + 1);
    const auto full = PredictiveDcfrPlus{2.3, 0., 5};
    const auto half = HalfPredictiveDcfrPlus{2.3, 0., 5};
    const Prediction first = half_first ? Prediction::half : Prediction::full;
    auto apply = [&](int seat, std::int64_t rt, std::int64_t at) {
        if (measured) measured->strategic_rows += std::count(seats.begin(), seats.end(), seat);
        if (half_first)
            apply_seat(s, work.q.data(), work.weighted.data(), counts, seats, seat, half, rt, at);
        else
            apply_seat(s, work.q.data(), work.weighted.data(), counts, seats, seat, full, rt, at);
    };
    for (std::int64_t k = 0; k < rounds; ++k) {
        const auto rt = budget.regret_clock + 1;
        const auto at = budget.average_clock + 1;
        const double fade = int_power((static_cast<double>(at) - 1.) / static_cast<double>(at), 5);
        const double discounted = discount(rt, full.alpha, full.damping);
        backend.prepare_safeguard(s.current);
        std::copy_n(s.current, scratch.previous.size(), scratch.previous.data());
        apply(0, rt, at);
        const auto selected = select_prediction(budget, half_first, fade, [&](Prediction rule) {
            if (measured) ++measured->attempts[static_cast<std::size_t>(rule)];
            if (rule != first) {
                for (std::size_t i = 0; i < s.rows; ++i) {
                    if (seats[i] != 0) continue;
                    if (measured) ++measured->candidate_policy_rows;
                    const auto j = i * s.width;
                    predict_row(s.current + j, scratch.previous.data() + j, s.regret + j,
                                s.innovation + j, static_cast<std::size_t>(counts[i]), discounted,
                                rule, scratch.exits);
                }
            }
            realization_from_sequences(game, s.current, work);
            if (measured) measured->candidate_reach_rows += game.rows();
            Improvement result;
            for (std::size_t i = 0; i < s.rows; ++i) {
                if (seats[i] != 0) continue;
                for (std::int64_t a = 0; a < counts[i]; ++a) {
                    const auto j = i * s.width + static_cast<std::size_t>(a);
                    result.add(work.weighted[j], s.innovation[j]);
                }
            }
            return result;
        });
        if (measured && selected != first) ++measured->interventions;
        backend.evaluate_candidate(s.current);
        apply(1, rt, at);
        budget.regret_clock = rt;
        budget.average_clock = at;
    }
}

}  // namespace negamix
