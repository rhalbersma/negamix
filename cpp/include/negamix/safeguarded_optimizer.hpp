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
    std::uint64_t clamps = 0;
    double worst_deficit = 0.;

    std::uint64_t rounds() const noexcept { return accepted[0] + accepted[1] + accepted[2]; }
};

struct PredictionScratch {
    std::vector<double> candidate, old_own;
    std::vector<long double> exits;

    std::size_t bytes() const noexcept {
        return (candidate.capacity() + old_own.capacity()) * sizeof(double) + exits.capacity() * sizeof(long double);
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
    long double centering_scale = 0.L;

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
            const long double tolerance = 64.L * std::numeric_limits<double>::epsilon() *
                                          (change.magnitude + change.centering_scale);
            if (next < -tolerance) throw std::runtime_error("negative monotone improvement account");
            budget.account = 0.;
            ++budget.clamps;
            budget.worst_deficit = std::max(budget.worst_deficit, static_cast<double>(-next));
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

template <class Game, class Workspace>
void clear_candidate_values(const Game& game, Workspace& work) {
    const auto width = static_cast<std::size_t>(game.width());
    for (std::size_t i = 0; i < game.rows(); ++i)
        if (game.seats()[i] == 1) std::fill_n(work.q.data() + i * width, width, 0.);
}

template <class Backend, int Kind>
void advance_reusing(Backend& backend, const StrategyView& s, const Schedule<Kind>& schedule,
                     std::int64_t start, std::int64_t end, std::int64_t rc, std::int64_t ac) {
    static_assert(Kind == 3 || Kind == 4);
    const auto& game = backend.game();
    auto& work = backend.workspace();
    for (auto k = start + 1; k <= end; ++k) {
        backend.prepare_safeguard(s.current);
        apply_seat(s, work.q.data(), work.weighted.data(), game.counts(), game.seats(), 0, schedule, rc + k, ac + k);
        realization_from_sequences(game, s.current, work);
        backend.evaluate_candidate(s.current);
        apply_seat(s, work.q.data(), work.weighted.data(), game.counts(), game.seats(), 1, schedule, rc + k, ac + k);
    }
}

template <class Backend>
void advance_safeguarded(Backend& backend, const StrategyView& s, std::int64_t rounds,
                         bool half_first, PredictionBudget& budget, PredictionScratch& scratch) {
    const int mode = half_first ? 2 : 1;
    if (rounds < 0 || (budget.mode && budget.mode != mode) ||
        rounds > std::numeric_limits<std::int64_t>::max() - std::max(budget.regret_clock, budget.average_clock))
        throw std::invalid_argument("invalid safeguard duration or optimizer switch");
    if (rounds == 0) return;
    const auto& game = backend.game();
    const auto& counts = game.counts();
    const auto& seats = game.seats();
    auto& work = backend.workspace();
    scratch.candidate.resize(s.rows * s.width);
    scratch.old_own.resize(s.rows);
    scratch.exits.reserve(s.width + 1);
    const auto full = PredictiveDcfrPlus{2.3, 0., 5};
    const auto half = HalfPredictiveDcfrPlus{2.3, 0., 5};
    for (std::int64_t k = 0; k < rounds; ++k) {
        PredictionBudget next = budget;
        next.mode = mode;
        const auto rt = ++next.regret_clock;
        const auto at = ++next.average_clock;
        const double fade = int_power((static_cast<double>(at) - 1.) / static_cast<double>(at), 5);
        const double previous_discount = discount(rt - 1, full.alpha, full.damping);
        const double discounted = discount(rt, full.alpha, full.damping);
        backend.prepare_safeguard(s.current);
        std::copy_n(s.current, scratch.candidate.size(), scratch.candidate.data());
        std::copy_n(work.own.data(), s.rows, scratch.old_own.data());
        long double centering_scale = 0.L;
        // Stage seat 0's innovations and accumulators in existing traversal
        // buffers. The caller's strategy and checkpoint remain unchanged.
        for (std::size_t i = 0; i < s.rows; ++i) {
            if (seats[i] != 0) continue;
            const auto j = i * s.width;
            double baseline = 0.;
            for (std::int64_t a = 0; a < counts[i]; ++a) {
                baseline += s.current[j + a] * work.q[j + a];
                centering_scale += std::abs(work.q[j + a]);
            }
            for (std::int64_t a = 0; a < counts[i]; ++a) {
                work.q[j + a] -= baseline;
                work.rewards[j + a] = numba_max(0., previous_discount * s.regret[j + a] + work.q[j + a]);
            }
        }
        select_prediction(next, half_first, fade, [&](Prediction rule) {
            for (std::size_t i = 0; i < s.rows; ++i) {
                if (seats[i] != 0) continue;
                const auto j = i * s.width;
                predict_row(scratch.candidate.data() + j, s.current + j, work.rewards.data() + j,
                            work.q.data() + j, static_cast<std::size_t>(counts[i]), discounted,
                            rule, scratch.exits);
            }
            realization_from_sequences(game, scratch.candidate.data(), work);
            Improvement result;
            result.centering_scale = centering_scale;
            for (std::size_t i = 0; i < s.rows; ++i) {
                if (seats[i] != 0) continue;
                for (std::int64_t a = 0; a < counts[i]; ++a) {
                    const auto j = i * s.width + static_cast<std::size_t>(a);
                    result.add(work.weighted[j], work.q[j]);
                }
            }
            return result;
        });
        // This backup only writes seat 1 action values, retaining seat 0's
        // staged gains. It can throw before any part of the round commits.
        backend.evaluate_candidate(scratch.candidate.data());
        for (std::size_t i = 0; i < s.rows; ++i) {
            if (seats[i] != 0) continue;
            for (std::int64_t a = 0; a < counts[i]; ++a) {
                const auto j = i * s.width + static_cast<std::size_t>(a);
                const double weighted = s.current[j] * scratch.old_own[i];
                s.average[j] = fade * s.average[j] + weighted;
                s.current[j] = scratch.candidate[j];
                s.regret[j] = work.rewards[j];
                s.innovation[j] = work.q[j];
            }
        }
        if (half_first)
            apply_seat(s, work.q.data(), work.weighted.data(), counts, seats, 1, half, rt, at);
        else
            apply_seat(s, work.q.data(), work.weighted.data(), counts, seats, 1, full, rt, at);
        budget = next;
    }
}

}  // namespace negamix
