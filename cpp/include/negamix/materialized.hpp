// SPDX-License-Identifier: BSL-1.0
// Materialized (stored-topology) histories and array kernels (generic_neural_tree.py).
//
// The history tree is generated once from the same rules and stored in preorder arrays exactly
// as generic_neural_tree.compile_tree lays it out (children slots, actor, information-set row,
// absolute chance, payoff / units, last own sequences, representative history, parents).
// Kernels then sweep the arrays: forward reach in preorder, values and counterfactual values in
// reverse preorder, best response by terminal scan plus reverse information-set reduction.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "implicit_game.hpp"
#include "optimizer.hpp"
#include "procedural.hpp"

namespace negamix {

struct HistoryArrays {
    std::vector<std::int32_t> children;  // [histories x degree], -1 padded
    std::vector<std::int8_t> owners;
    std::vector<std::int32_t> info;
    std::vector<double> chance;
    std::vector<double> payoff;          // payoff / units
    std::vector<Sequence> seq;           // [histories x 2] last own sequences
    std::vector<std::int32_t> reps;      // representative history per row
    std::size_t degree = 0;

    std::size_t histories() const noexcept { return owners.size(); }
    std::size_t bytes() const noexcept {
        return children.size() * sizeof(std::int32_t) + owners.size() * sizeof(std::int8_t) +
               info.size() * sizeof(std::int32_t) + chance.size() * sizeof(double) +
               payoff.size() * sizeof(double) + seq.size() * sizeof(Sequence) + reps.size() * sizeof(std::int32_t);
    }
};

template <GameRules R>
HistoryArrays materialize(const ImplicitGame<R>& game) {
    using Ctx = typename ImplicitGame<R>::Ctx;
    HistoryArrays t;
    const std::size_t n = game.histories();
    t.owners.reserve(n);
    t.info.reserve(n);
    t.chance.reserve(n);
    t.payoff.reserve(n);
    t.seq.reserve(2 * n);
    std::vector<std::array<std::int32_t, R::max_edges>> slots;
    std::vector<std::uint8_t> degrees;
    slots.reserve(n);
    degrees.reserve(n);
    const double units = game.rules().units();
    auto walk = [&](auto&& self, const Ctx& ctx) -> std::int32_t {
        const auto h = static_cast<std::int32_t>(t.owners.size());
        const int actor = R::actor(ctx.state);
        const std::int32_t row = actor >= 0 ? game.info(ctx) : -1;
        t.owners.push_back(static_cast<std::int8_t>(actor));
        t.info.push_back(row);
        t.chance.push_back(ctx.chance);
        t.payoff.push_back(actor == terminal_actor ? R::payoff(ctx.state) / units : 0. / units);
        t.seq.push_back(ctx.seq[0]);
        t.seq.push_back(ctx.seq[1]);
        slots.emplace_back();
        degrees.push_back(0);
        if (actor == terminal_actor) return h;
        EdgeBuffer<R> edges;
        game.expand(ctx, edges);
        degrees[static_cast<std::size_t>(h)] = static_cast<std::uint8_t>(edges.size());
        for (std::size_t a = 0; a < edges.size(); ++a) {
            const std::int32_t c = self(self, game.child(ctx, static_cast<int>(a), edges[a], actor, row));
            slots[static_cast<std::size_t>(h)][a] = c;
        }
        return h;
    };
    walk(walk, game.root());
    t.degree = *std::max_element(degrees.begin(), degrees.end());
    t.children.assign(t.owners.size() * t.degree, -1);
    for (std::size_t h = 0; h < t.owners.size(); ++h)
        for (std::size_t a = 0; a < degrees[h]; ++a) t.children[h * t.degree + a] = slots[h][a];
    t.reps.assign(game.rows(), -1);
    for (std::size_t h = 0; h < t.owners.size(); ++h)
        if (t.info[h] >= 0) t.reps[static_cast<std::size_t>(t.info[h])] = static_cast<std::int32_t>(h);
    return t;
}

// Array kernels over a materialized game.
template <GameRules R>
class Materialized {
public:
    using Game = ImplicitGame<R>;
    static constexpr int passes_per_round = 4;

    explicit Materialized(const Game& game) : game_(&game), t_(materialize(game)) {
        reach_.resize(2 * t_.histories());
        value_.resize(t_.histories());
        work_.ensure(game.rows(), static_cast<std::size_t>(game.width()));
    }

    const Game& game() const noexcept { return *game_; }
    const HistoryArrays& arrays() const noexcept { return t_; }
    Workspace& workspace() noexcept { return work_; }
    const std::vector<double>& reach() const noexcept { return reach_; }
    const std::vector<double>& values() const noexcept { return value_; }
    std::size_t scratch_bytes() const noexcept {
        return (reach_.capacity() + value_.capacity()) * sizeof(double) + work_.bytes();
    }

    // generic_neural_tree.forward
    void forward(const double* p) noexcept {
        const auto w = static_cast<std::size_t>(game_->width());
        const std::size_t d = t_.degree;
        reach_[0] = 1.;
        reach_[1] = 1.;
        for (std::size_t h = 0; h < t_.histories(); ++h) {
            const int actor = t_.owners[h];
            const std::int32_t* ch = t_.children.data() + h * d;
            for (std::size_t a = 0; a < d; ++a) {
                const std::int32_t c = ch[a];
                if (c < 0) break;
                const auto cc = static_cast<std::size_t>(c);
                reach_[2 * cc] = reach_[2 * h];
                reach_[2 * cc + 1] = reach_[2 * h + 1];
                if (actor >= 0) reach_[2 * cc + static_cast<std::size_t>(actor)] *= p[static_cast<std::size_t>(t_.info[h]) * w + a];
            }
        }
    }

    // generic_neural_tree.evaluate (also fills values(), belief_bootstrap_game.values when q unused)
    double evaluate(const double* p, int seat) noexcept {
        const auto w = static_cast<std::size_t>(game_->width());
        const std::size_t d = t_.degree;
        std::fill(work_.q.begin(), work_.q.end(), 0.);
        double* q = work_.q.data();
        for (std::size_t h = t_.histories(); h-- > 0;) {
            const int actor = t_.owners[h];
            if (actor == terminal_actor) {
                value_[h] = t_.payoff[h];
                continue;
            }
            const std::int32_t* ch = t_.children.data() + h * d;
            const auto i = static_cast<std::size_t>(t_.info[h]);
            double total = 0.;
            for (std::size_t a = 0; a < d; ++a) {
                const std::int32_t c = ch[a];
                if (c < 0) break;
                const auto cc = static_cast<std::size_t>(c);
                if (actor == chance_actor) {
                    total += (t_.chance[cc] / t_.chance[h]) * value_[cc];
                } else {
                    total += p[i * w + a] * value_[cc];
                    if (actor == seat)
                        q[i * w + a] += static_cast<double>(1 - 2 * seat) * t_.chance[h] *
                                        reach_[2 * h + static_cast<std::size_t>(1 - seat)] * value_[cc];
                }
            }
            value_[h] = total;
        }
        return value_[0];
    }

    // belief_bootstrap_game.values: v(h) = 0, then += prob * v(child) in slot order.
    void history_values(const double* p) noexcept {
        const auto w = static_cast<std::size_t>(game_->width());
        const std::size_t d = t_.degree;
        for (std::size_t h = t_.histories(); h-- > 0;) {
            const int actor = t_.owners[h];
            if (actor == terminal_actor) {
                value_[h] = t_.payoff[h];
                continue;
            }
            value_[h] = 0.;
            const std::int32_t* ch = t_.children.data() + h * d;
            for (std::size_t a = 0; a < d; ++a) {
                const std::int32_t c = ch[a];
                if (c < 0) break;
                const auto cc = static_cast<std::size_t>(c);
                const double prob = actor == chance_actor ? t_.chance[cc] / t_.chance[h]
                                                          : p[static_cast<std::size_t>(t_.info[h]) * w + a];
                value_[h] += prob * value_[cc];
            }
        }
    }

    // generic_neural_tree.realization
    void realization(const double* p) noexcept {
        const auto w = static_cast<std::size_t>(game_->width());
        const auto& seats = game_->seats();
        for (std::size_t i = 0; i < game_->rows(); ++i) {
            const double own = reach_[2 * static_cast<std::size_t>(t_.reps[i]) + static_cast<std::size_t>(seats[i])];
            for (std::size_t a = 0; a < w; ++a) work_.weighted[i * w + a] = p[i * w + a] * own;
        }
    }

    template <int Kind, class Observe = std::nullptr_t>
    void round(const StrategyView& s, const Schedule<Kind>& schedule, std::int64_t rt, std::int64_t at,
               Observe&& observe = nullptr) {
        for (int seat = 0; seat < 2; ++seat) {
            forward(s.current);
            const double root = evaluate(s.current, seat);
            realization(s.current);
            apply_seat(s, work_.q.data(), work_.weighted.data(), game_->counts(), game_->seats(), seat, schedule, rt,
                       at);
            if constexpr (!std::is_same_v<std::decay_t<Observe>, std::nullptr_t>) observe(seat, root);
        }
    }

    template <int Kind>
    void advance(const StrategyView& s, const Schedule<Kind>& schedule, std::int64_t start, std::int64_t end,
                 std::int64_t regret_clock = 0, std::int64_t average_clock = 0) {
        for (std::int64_t k = start + 1; k <= end; ++k) round(s, schedule, regret_clock + k, average_clock + k);
    }

    // Counterfactual action values of `seat` under p into workspace().q; returns the root value.
    double seat_values(const double* p, int seat) noexcept {
        forward(p);
        return evaluate(p, seat);
    }

    // Sequence-form utility gradient of both seats (see Procedural::sequence_values), terminals in preorder.
    std::array<double, 2> sequence_values(const double* p, double* out) noexcept {
        forward(p);
        const auto w = static_cast<std::size_t>(game_->width());
        std::fill(out, out + game_->rows() * w, 0.);
        std::array<double, 2> results{0., 0.};
        for (std::size_t h = 0; h < t_.histories(); ++h) {
            if (t_.owners[h] != terminal_actor) continue;
            for (int seat = 0; seat < 2; ++seat) {
                const Sequence s = t_.seq[2 * h + static_cast<std::size_t>(seat)];
                const double val = static_cast<double>(1 - 2 * seat) * t_.chance[h] *
                                   reach_[2 * h + static_cast<std::size_t>(1 - seat)] * t_.payoff[h];
                if (s.info < 0) results[static_cast<std::size_t>(seat)] += val;
                else out[static_cast<std::size_t>(s.info) * w + static_cast<std::size_t>(s.action)] += val;
            }
        }
        return results;
    }

    // Counterfactual mass of the rows of `seat` (chance * opponent reach summed over the row's histories).
    void counterfactual_mass(const double* p, int seat, double* out) noexcept {
        forward(p);
        std::fill(out, out + game_->rows(), 0.);
        for (std::size_t h = 0; h < t_.histories(); ++h)
            if (t_.owners[h] == seat)
                out[static_cast<std::size_t>(t_.info[h])] +=
                    t_.chance[h] * reach_[2 * h + static_cast<std::size_t>(1 - seat)];
    }

    // generic_neural_tree.best_responses
    std::array<double, 2> best_responses(const double* p) noexcept {
        forward(p);
        const auto w = static_cast<std::size_t>(game_->width());
        const auto& counts = game_->counts();
        const auto& seats = game_->seats();
        const auto& parents = game_->parents();
        std::array<double, 2> results{0., 0.};
        for (int seat = 0; seat < 2; ++seat) {
            std::fill(work_.rewards.begin(), work_.rewards.end(), 0.);
            double* weighted = work_.rewards.data();
            for (std::size_t h = 0; h < t_.histories(); ++h) {
                if (t_.owners[h] != terminal_actor) continue;
                const Sequence s = t_.seq[2 * h + static_cast<std::size_t>(seat)];
                const double val = static_cast<double>(1 - 2 * seat) * t_.chance[h] *
                                   reach_[2 * h + static_cast<std::size_t>(1 - seat)] * t_.payoff[h];
                if (s.info < 0) results[static_cast<std::size_t>(seat)] += val;
                else weighted[static_cast<std::size_t>(s.info) * w + static_cast<std::size_t>(s.action)] += val;
            }
            for (std::size_t i = game_->rows(); i-- > 0;) {
                if (seats[i] != seat) continue;
                const double* row = weighted + i * w;
                double v = row[0];
                for (std::int64_t a = 1; a < counts[i]; ++a) v = row[a] > v ? row[a] : v;
                const Sequence s = parents[i];
                if (s.info < 0) results[static_cast<std::size_t>(seat)] += v;
                else weighted[static_cast<std::size_t>(s.info) * w + static_cast<std::size_t>(s.action)] += v;
            }
        }
        return results;
    }

    double exploit(const double* p) noexcept {
        const auto v = best_responses(p);
        const double half = (v[0] + v[1]) / 2.;
        return half > 0. ? half : 0.;
    }

private:
    const Game* game_;
    HistoryArrays t_;
    std::vector<double> reach_, value_;
    Workspace work_;
};

}  // namespace negamix
