// SPDX-License-Identifier: BSL-1.0
// Brown-style negative-regret retention (S10d'.1): a representation change only, no pruning.
//
// The control optimizer (optimizer.hpp, safeguarded_optimizer.hpp) stores clipped regret
// Q_t = [d_{t-1} Q_{t-1} + g_t]_+. The retained representation stores a signed regret R~ in the
// same array instead (Brown & Sandholm 2015, section 4.2; C5 Theorem 1):
//
//   R~_t = d_{t-1} R~_{t-1} + g_t   if R~_{t-1} > 0,
//   R~_t = g_t                      if R~_{t-1} <= 0 and g_t > 0,
//   R~_t = nu R~_{t-1} + g_t        otherwise,
//
// with nu = 1 (pure Brown retention) or nu = 1/2 (discounted retention). By induction
// [R~_t]_+ == Q_t bitwise in floating point, and every policy, prediction, average, clock and
// guard decision depends on the regret only through [R~]_+, so the whole unpruned trajectory is
// that of the control. The retained negative part is carried but never used for play here.
//
// The control code is not modified. This header adds parallel entry points that take a
// `RetainedView` (a distinct type, so a signed regret array cannot be handed to the clipped
// control by accident) and reuse the control's predictor (`predict_row`), selector
// (`select_prediction`) and traversals unchanged, feeding them [R~]_+.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "optimizer.hpp"
#include "safeguarded_optimizer.hpp"

namespace negamix {

// Negative-part rule R |-> nu * R applied while R~ <= 0 and the gain is not positive.
struct Retention {
    double nu = 1.;
};

// Signed (retained) strategic state. `state.regret` holds R~, not Q; the other three arrays have
// the control's meaning.
struct RetainedView {
    StrategyView state;
    Retention retention;
};

// The clipped recurrences with a positive-part regret: CFR+, DCFR+, PDCFR+ and half-PDCFR+.
// DCFR (Kind 1) keeps signed regret already and is not a retention target.
template <int Kind>
concept Retainable = Kind == 0 || Kind == 2 || Kind == 3 || Kind == 4;

// The policy-relevant coordinate Q = [R~]_+, with numba's select (always +0 at zero).
inline double positive_part(double retained) noexcept { return numba_max(0., retained); }

// One step of C5 Theorem 1. `positive` is the control's discount of positive regret d_{t-1}.
inline double retain(double retained, double gain, double positive, double nu) noexcept {
    if (retained > 0.) return positive * retained + gain;
    if (gain > 0.) return gain;
    return nu * retained + gain;
}

// The truthful conversion of a control (clipped) regret array into the retained representation:
// R~ := Q. Every negative history is lost, but by Theorem 1 the continued trajectory is the
// control's exactly (Q >= 0 makes [R~]_+ == Q at the restart). Rejects arrays that cannot be
// clipped regret (a negative or NaN entry), which is how a mislabelled signed array is caught.
inline void retained_from_clipped(std::span<const double> clipped, std::span<double> retained) {
    if (clipped.size() != retained.size()) throw std::invalid_argument("retained conversion size mismatch");
    for (std::size_t k = 0; k < clipped.size(); ++k)
        if (!(clipped[k] >= 0.)) throw std::invalid_argument("clipped regret must be nonnegative");
    std::copy(clipped.begin(), clipped.end(), retained.begin());
}

// The lossy export to the control representation: Q := [R~]_+.
inline void clipped_from_retained(std::span<const double> retained, std::span<double> clipped) {
    if (clipped.size() != retained.size()) throw std::invalid_argument("retained conversion size mismatch");
    for (std::size_t k = 0; k < retained.size(); ++k) clipped[k] = positive_part(retained[k]);
}

// apply_seat (optimizer.hpp) on the retained representation. The arithmetic of every quantity
// other than the stored regret is the control's, in the control's order.
template <int Kind>
    requires Retainable<Kind>
void apply_seat_retained(const RetainedView& v, const double* q, const double* weighted,
                         std::span<const std::int64_t> counts, std::span<const std::int64_t> seats, int seat,
                         const Schedule<Kind>& schedule, std::int64_t rt, std::int64_t at) noexcept {
    const StrategyView& s = v.state;
    const double nu = v.retention.nu;
    const double fade = int_power((static_cast<double>(at) - 1.) / static_cast<double>(at), schedule.gamma);
    const double previous_positive = Kind == 0 ? 1. : discount(rt - 1, schedule.alpha, schedule.damping);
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
            r[a] = retain(r[a], gain, previous_positive, nu);
            double running = positive_part(r[a]);
            if constexpr (Kind == 3) running = predicted_fade * running + gain;
            if constexpr (Kind == 4) running = predicted_fade * running + (0.5 * predicted_fade) * gain;
            p[a] = numba_max(0., running);
            mass += p[a];
        }
        for (std::size_t a = 0; a < n; ++a) p[a] = mass > 0. ? p[a] / mass : 1. / static_cast<double>(n);
    }
}

// One seat's feedback (counterfactual values into work.q, realization into work.weighted) through
// whichever traversal interface the backend offers, exactly as its own `round` performs it.
template <class Backend>
double seat_feedback(Backend& backend, const double* p, int seat) {
    double root;
    if constexpr (requires { backend.seat_values(p, seat); }) {
        root = backend.seat_values(p, seat);
    } else {
        backend.forward(p);
        root = backend.evaluate(p, seat);
    }
    backend.realization(p);
    return root;
}

// Backend::round / Backend::advance on the retained representation (cfr_optimizer.batch order).
template <class Backend, int Kind>
    requires Retainable<Kind>
void round_retained(Backend& backend, const RetainedView& v, const Schedule<Kind>& schedule, std::int64_t rt,
                    std::int64_t at) {
    const auto& game = backend.game();
    auto& work = backend.workspace();
    for (int seat = 0; seat < 2; ++seat) {
        seat_feedback(backend, v.state.current, seat);
        apply_seat_retained(v, work.q.data(), work.weighted.data(), game.counts(), game.seats(), seat, schedule, rt,
                            at);
    }
}

template <class Backend, int Kind>
    requires Retainable<Kind>
void advance_retained(Backend& backend, const RetainedView& v, const Schedule<Kind>& schedule, std::int64_t start,
                      std::int64_t end, std::int64_t regret_clock = 0, std::int64_t average_clock = 0) {
    for (std::int64_t k = start + 1; k <= end; ++k)
        round_retained(backend, v, schedule, regret_clock + k, average_clock + k);
}

// Prediction scratch of the guarded path plus one row of [R~]_+ handed to `predict_row`.
struct RetainedPredictionScratch {
    PredictionScratch prediction;
    std::vector<double> positive;

    std::size_t bytes() const noexcept { return prediction.bytes() + positive.capacity() * sizeof(double); }
};

// advance_safeguarded (safeguarded_optimizer.hpp) on the retained representation: the
// realized-improvement-guarded PDCFR+ (b-pdcfr+, bh-pdcfr+), i.e. C5's R-PDCFR+. The guard, its
// budget and the candidate predictions are the control's functions applied to [R~]_+.
template <class Backend>
void advance_safeguarded_retained(Backend& backend, const RetainedView& v, std::int64_t rounds, bool half_first,
                                  PredictionBudget& budget, RetainedPredictionScratch& scratch,
                                  PredictionWork* measured = nullptr) {
    const StrategyView& s = v.state;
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
    scratch.prediction.previous.resize(s.rows * s.width);
    scratch.prediction.exits.reserve(s.width + 1);
    scratch.positive.resize(s.width);
    const auto full = PredictiveDcfrPlus{2.3, 0., 5};
    const auto half = HalfPredictiveDcfrPlus{2.3, 0., 5};
    const Prediction first = half_first ? Prediction::half : Prediction::full;
    auto apply = [&](int seat, std::int64_t rt, std::int64_t at) {
        if (measured) measured->strategic_rows += std::count(seats.begin(), seats.end(), seat);
        if (half_first)
            apply_seat_retained(v, work.q.data(), work.weighted.data(), counts, seats, seat, half, rt, at);
        else
            apply_seat_retained(v, work.q.data(), work.weighted.data(), counts, seats, seat, full, rt, at);
    };
    for (std::int64_t k = 0; k < rounds; ++k) {
        const auto rt = budget.regret_clock + 1;
        const auto at = budget.average_clock + 1;
        const double fade = int_power((static_cast<double>(at) - 1.) / static_cast<double>(at), 5);
        const double discounted = discount(rt, full.alpha, full.damping);
        backend.prepare_safeguard(s.current);
        std::copy_n(s.current, scratch.prediction.previous.size(), scratch.prediction.previous.data());
        apply(0, rt, at);
        const auto selected = select_prediction(budget, half_first, fade, [&](Prediction rule) {
            if (measured) ++measured->attempts[static_cast<std::size_t>(rule)];
            if (rule != first) {
                for (std::size_t i = 0; i < s.rows; ++i) {
                    if (seats[i] != 0) continue;
                    if (measured) ++measured->candidate_policy_rows;
                    const auto j = i * s.width;
                    const auto n = static_cast<std::size_t>(counts[i]);
                    for (std::size_t a = 0; a < n; ++a) scratch.positive[a] = positive_part(s.regret[j + a]);
                    predict_row(s.current + j, scratch.prediction.previous.data() + j, scratch.positive.data(),
                                s.innovation + j, n, discounted, rule, scratch.prediction.exits);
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

// Transaction snapshot for speculative rounds: the four strategic arrays (the regret array holds
// R~, so retained negatives are captured), the guard budget and its clocks. Restoring leaves no
// trace of a rejected round. The footprint equals the control's snapshot: the signed regret
// replaces the clipped one rather than being stored beside it.
class RetainedSnapshot {
public:
    void capture(const RetainedView& v, const PredictionBudget& budget) {
        const std::size_t n = v.state.rows * v.state.width;
        data_.resize(4 * n);
        std::copy_n(v.state.current, n, data_.data());
        std::copy_n(v.state.regret, n, data_.data() + n);
        std::copy_n(v.state.average, n, data_.data() + 2 * n);
        std::copy_n(v.state.innovation, n, data_.data() + 3 * n);
        budget_ = budget;
        nu_ = v.retention.nu;
    }

    void restore(const RetainedView& v, PredictionBudget& budget) const {
        const std::size_t n = v.state.rows * v.state.width;
        if (data_.size() != 4 * n || nu_ != v.retention.nu) throw std::invalid_argument("snapshot does not match state");
        std::copy_n(data_.data(), n, v.state.current);
        std::copy_n(data_.data() + n, n, v.state.regret);
        std::copy_n(data_.data() + 2 * n, n, v.state.average);
        std::copy_n(data_.data() + 3 * n, n, v.state.innovation);
        budget = budget_;
    }

    std::size_t bytes() const noexcept { return data_.capacity() * sizeof(double) + sizeof(PredictionBudget); }

private:
    std::vector<double> data_;
    PredictionBudget budget_;
    double nu_ = 1.;
};

// Diagnostics of the retained state (no effect on play): how much negative history is carried.
struct RetainedCensus {
    std::size_t negative = 0;      // legal coordinates with R~ < 0
    std::size_t nonpositive = 0;   // legal coordinates with R~ <= 0
    double most_negative = 0.;     // min R~ over legal coordinates (0 if none negative)
};

inline RetainedCensus census(const RetainedView& v, std::span<const std::int64_t> counts) noexcept {
    RetainedCensus c;
    for (std::size_t i = 0; i < counts.size(); ++i)
        for (std::int64_t a = 0; a < counts[i]; ++a) {
            const double r = v.state.regret[i * v.state.width + static_cast<std::size_t>(a)];
            c.negative += r < 0.;
            c.nonpositive += r <= 0.;
            c.most_negative = std::min(c.most_negative, r);
        }
    return c;
}

}  // namespace negamix
