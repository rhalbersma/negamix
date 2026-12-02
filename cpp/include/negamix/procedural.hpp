// SPDX-License-Identifier: BSL-1.0
// Procedural (regenerated-topology) traversals: CFR rounds, exact best response.
//
// Arithmetic order is that of four_quadrant_cfr.procedural_round, which is bitwise identical to
// the materialized array kernels: actions are visited in reverse slot order (so counterfactual
// value additions occur in the array kernel's reverse-history order), and each node's value is
// the slot-order sum of probability * child value; chance probabilities are ratios of absolute
// chance (child.chance / ctx.chance). Own realization reach comes from the unique parent
// sequence. The recursion uses only stack-resident fixed-capacity buffers.
#pragma once

#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#include "boundary.hpp"
#include "implicit_game.hpp"
#include "optimizer.hpp"

namespace negamix {

// Per-traversal scratch arrays, allocated once.
struct Workspace {
    std::vector<double> q, weighted, own, rewards;
    void ensure(std::size_t rows, std::size_t width) {
        q.resize(rows * width);
        weighted.resize(rows * width);
        own.resize(rows);
        rewards.resize(rows * width);
    }
    std::size_t bytes() const noexcept {
        return (q.capacity() + weighted.capacity() + own.capacity() + rewards.capacity()) * sizeof(double);
    }
};

template <GameRules R, class Boundary = TerminalPayoff>
    requires BoundaryEvaluator<Boundary, ImplicitGame<R>>
class Procedural {
public:
    using Game = ImplicitGame<R>;
    using Ctx = typename Game::Ctx;
    static constexpr int passes_per_round = 2;

    explicit Procedural(const Game& game, Boundary boundary = {}) : game_(&game), boundary_(boundary) {
        work_.ensure(game.rows(), static_cast<std::size_t>(game.width()));
    }

    const Game& game() const noexcept { return *game_; }
    Workspace& workspace() noexcept { return work_; }

    // One seat's counterfactual values q (into work.q) under policy p; returns the root value.
    double seat_values(const double* p, int seat) {
        std::fill(work_.q.begin(), work_.q.end(), 0.);
        p_ = p;
        q_ = work_.q.data();
        seat_ = seat;
        return visit(game_->root(), 1., 1.);
    }

    // Own realization weights p[i] * own reach(i) via parent sequences (into work.weighted).
    void realization(const double* p) {
        const auto w = static_cast<std::size_t>(game_->width());
        const auto& parents = game_->parents();
        for (std::size_t i = 0; i < game_->rows(); ++i) {
            const Sequence s = parents[i];
            work_.own[i] = s.info >= 0 ? work_.own[static_cast<std::size_t>(s.info)] *
                                             p[static_cast<std::size_t>(s.info) * w + static_cast<std::size_t>(s.action)]
                                       : 1.;
        }
        for (std::size_t i = 0; i < game_->rows(); ++i)
            for (std::size_t a = 0; a < w; ++a) work_.weighted[i * w + a] = p[i * w + a] * work_.own[i];
    }

    // One full round t: per seat, traverse, realize and update (cfr_optimizer.step order).
    template <int Kind, class Observe = std::nullptr_t>
    void round(const StrategyView& s, const Schedule<Kind>& schedule, std::int64_t rt, std::int64_t at,
               Observe&& observe = nullptr) {
        for (int seat = 0; seat < 2; ++seat) {
            const double root = seat_values(s.current, seat);
            realization(s.current);
            apply_seat(s, work_.q.data(), work_.weighted.data(), game_->counts(), game_->seats(), seat, schedule, rt,
                       at);
            if constexpr (!std::is_same_v<std::decay_t<Observe>, std::nullptr_t>) observe(seat, root);
        }
    }

    // cfr_optimizer.batch: rounds start+1 .. end with clock offsets.
    template <int Kind>
    void advance(const StrategyView& s, const Schedule<Kind>& schedule, std::int64_t start, std::int64_t end,
                 std::int64_t regret_clock = 0, std::int64_t average_clock = 0) {
        for (std::int64_t k = start + 1; k <= end; ++k) round(s, schedule, regret_clock + k, average_clock + k);
    }

    // Sequence-form utility gradient of both seats under profile p: out[(I, a)] is the sum over terminals
    // whose last own sequence of seat(I) is (I, a) of (+-) chance * opponent reach * payoff ([rows x width],
    // overwritten). Returns the contributions of terminals reached without an own decision (empty sequence).
    std::array<double, 2> sequence_values(const double* p, double* out) {
        std::fill(out, out + game_->rows() * static_cast<std::size_t>(game_->width()), 0.);
        values_ = {0., 0.};
        p_ = p;
        pooled_ = out;
        terminals(game_->root(), 1., 1.);
        return values_;
    }

    // Counterfactual mass of the rows of `seat`: sum over the row's histories of chance * opponent reach
    // (out[rows], entries of the other seat's rows left untouched after zeroing).
    void counterfactual_mass(const double* p, int seat, double* out) {
        std::fill(out, out + game_->rows(), 0.);
        p_ = p;
        mass_ = out;
        seat_ = seat;
        masses(game_->root(), 1., 1.);
    }

    // Exact best-response seat values (generic_neural_tree.best_responses order).
    std::array<double, 2> best_responses(const double* p) {
        std::fill(work_.rewards.begin(), work_.rewards.end(), 0.);
        values_ = {0., 0.};
        p_ = p;
        pooled_ = work_.rewards.data();
        terminals(game_->root(), 1., 1.);
        const auto w = static_cast<std::size_t>(game_->width());
        const auto& counts = game_->counts();
        const auto& seats = game_->seats();
        const auto& parents = game_->parents();
        for (std::size_t i = game_->rows(); i-- > 0;) {
            const double* row = work_.rewards.data() + i * w;
            double v = row[0];
            for (std::int64_t a = 1; a < counts[i]; ++a) v = row[a] > v ? row[a] : v;
            const Sequence s = parents[i];
            if (s.info < 0) values_[static_cast<std::size_t>(seats[i])] += v;
            else work_.rewards[static_cast<std::size_t>(s.info) * w + static_cast<std::size_t>(s.action)] += v;
        }
        return values_;
    }

    double exploit(const double* p) {
        const auto v = best_responses(p);
        const double half = (v[0] + v[1]) / 2.;
        return half > 0. ? half : 0.;
    }

private:
    double visit(const Ctx& ctx, double r0, double r1) {
        if (boundary_.stops(*game_, ctx)) return boundary_.value(*game_, ctx);
        const int actor = R::actor(ctx.state);
        const std::int32_t info = actor >= 0 ? game_->info(ctx) : -1;
        EdgeBuffer<R> edges;
        game_->expand(ctx, edges);
        const std::size_t n = edges.size();
        std::array<double, R::max_edges> contributions;
        const auto w = static_cast<std::size_t>(game_->width());
        for (std::size_t a = n; a-- > 0;) {
            const Ctx child = game_->child(ctx, static_cast<int>(a), edges[a], actor, info);
            double probability, value;
            if (actor == chance_actor) {
                probability = child.chance / ctx.chance;
                value = visit(child, r0, r1);
            } else {
                probability = p_[static_cast<std::size_t>(info) * w + a];
                if (actor == 0) value = visit(child, r0 * probability, r1);
                else value = visit(child, r0, r1 * probability);
                if (actor == seat_) {
                    const double other = seat_ == 0 ? r1 : r0;
                    q_[static_cast<std::size_t>(info) * w + a] +=
                        static_cast<double>(1 - 2 * seat_) * ctx.chance * other * value;
                }
            }
            contributions[a] = probability * value;
        }
        double total = 0.;
        for (std::size_t a = 0; a < n; ++a) total += contributions[a];
        return total;
    }

    // Terminal coefficients pooled by last own sequence, in forward depth-first order.
    void terminals(const Ctx& ctx, double r0, double r1) {
        const int actor = R::actor(ctx.state);
        if (actor == terminal_actor) {
            const double payoff = R::payoff(ctx.state) / game_->rules().units();
            const auto w = static_cast<std::size_t>(game_->width());
            for (int seat = 0; seat < 2; ++seat) {
                const double other = seat == 0 ? r1 : r0;
                const double contribution = static_cast<double>(1 - 2 * seat) * ctx.chance * other * payoff;
                const Sequence s = ctx.seq[seat];
                if (s.info < 0) values_[static_cast<std::size_t>(seat)] += contribution;
                else pooled_[static_cast<std::size_t>(s.info) * w + static_cast<std::size_t>(s.action)] += contribution;
            }
            return;
        }
        const std::int32_t info = actor >= 0 ? game_->info(ctx) : -1;
        EdgeBuffer<R> edges;
        game_->expand(ctx, edges);
        const auto w = static_cast<std::size_t>(game_->width());
        for (std::size_t a = 0; a < edges.size(); ++a) {
            const Ctx child = game_->child(ctx, static_cast<int>(a), edges[a], actor, info);
            if (actor == 0) terminals(child, r0 * p_[static_cast<std::size_t>(info) * w + a], r1);
            else if (actor == 1) terminals(child, r0, r1 * p_[static_cast<std::size_t>(info) * w + a]);
            else terminals(child, r0, r1);
        }
    }

    void masses(const Ctx& ctx, double r0, double r1) {
        const int actor = R::actor(ctx.state);
        if (actor == terminal_actor) return;
        const std::int32_t info = actor >= 0 ? game_->info(ctx) : -1;
        if (actor == seat_) mass_[static_cast<std::size_t>(info)] += ctx.chance * (seat_ == 0 ? r1 : r0);
        EdgeBuffer<R> edges;
        game_->expand(ctx, edges);
        const auto w = static_cast<std::size_t>(game_->width());
        for (std::size_t a = 0; a < edges.size(); ++a) {
            const Ctx child = game_->child(ctx, static_cast<int>(a), edges[a], actor, info);
            if (actor == 0) masses(child, r0 * p_[static_cast<std::size_t>(info) * w + a], r1);
            else if (actor == 1) masses(child, r0, r1 * p_[static_cast<std::size_t>(info) * w + a]);
            else masses(child, r0, r1);
        }
    }

    const Game* game_;
    Boundary boundary_;
    Workspace work_;
    double* pooled_ = nullptr;
    double* mass_ = nullptr;
    const double* p_ = nullptr;
    double* q_ = nullptr;
    int seat_ = 0;
    std::array<double, 2> values_{};
};

}  // namespace negamix
