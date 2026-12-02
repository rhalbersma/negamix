// SPDX-License-Identifier: BSL-1.0
// Public beliefs and exact belief / value / counterfactual-value targets
// (belief_bootstrap_game.Benchmark, procedural_benchmark.ProceduralBenchmark,
//  ld6_benchmark.LD6Benchmark).
//
// Public structures (per public decision state `obs`): seat, legal actions, absolute chance
// compatibility C[obs, type0, type1], public parent (obs, action), depth, private-type prefix
// map, chance factors (independent private chance), CFV mask. Targets for a policy p:
//   reach (inputs):   per-seat type reach propagated along public parents,
//   beliefs:          dense joint posterior (card removal) or product factors (independent chance),
//   values:           conditional continuation values, counterfactual values, opponent masses.
// Reductions reproduce NumPy's order (pairwise along contiguous axes, sequential across strided
// axes); history accumulations follow the materialized preorder.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "implicit_game.hpp"
#include "materialized.hpp"
#include "numeric.hpp"

namespace negamix {

struct TargetArrays {
    std::vector<double> joint, fallback;     // [N, C*C] (empty for factored beliefs)
    std::vector<std::uint8_t> reachable;     // [N]
    std::vector<double> weight;              // [N]
    std::vector<double> value;               // [N]
    std::vector<double> cfv, conditional;    // [N, 2, C, W+1]
    std::vector<double> opponent_mass;       // [N, 2, C]
};

struct DecisionRecord {
    std::int64_t history, obs, a, b;
};

template <GameRules R>
class PublicBeliefs {
public:
    using Game = ImplicitGame<R>;
    using Ctx = typename Game::Ctx;
    static constexpr BeliefModel model = belief_model<R>();

    explicit PublicBeliefs(const Game& game) : game_(&game) {
        n_ = static_cast<std::size_t>(game.observations());
        c_ = static_cast<std::size_t>(belief_channels(game.rules()));
        w_ = static_cast<std::size_t>(game.width());
        ntypes_ = model == BeliefModel::matrix ? 1 : c_;
        seat_.assign(n_, 0);
        legal_.assign(n_ * w_, 0);
        row_of_.assign(n_ * c_, -1);
        for (std::size_t i = 0; i < game.rows(); ++i) {
            const auto obs = static_cast<std::size_t>(game.groups()[i][0]);
            const auto rank = static_cast<std::size_t>(game.groups()[i][1]);
            seat_[obs] = game.seats()[i];
            for (std::int64_t a = 0; a < game.counts()[i]; ++a) legal_[obs * w_ + static_cast<std::size_t>(a)] = 1;
            row_of_[obs * c_ + rank] = static_cast<std::int32_t>(i);
        }
        chance_.assign(n_ * c_ * c_, 0.);
        parent_.assign(2 * n_, -1);
        depth_.assign(n_, 0);
        rolls_.assign(2 * n_, -1);
        scale_ = 1.;
        walk(game.root(), Sequence{}, 0);
        const std::size_t cc = c_ * c_;
        prior_.resize(n_ * cc);
        total_.resize(n_);
        for (std::size_t o = 0; o < n_; ++o) {
            total_[o] = pairwise_sum(chance_.data() + o * cc, cc);
            for (std::size_t k = 0; k < cc; ++k) prior_[o * cc + k] = chance_[o * cc + k] / total_[o];
        }
        std::int64_t deepest = 0;
        for (auto d : depth_) deepest = d > deepest ? d : deepest;
        for (std::int64_t d = 0; d <= deepest; ++d)
            for (std::size_t o = 0; o < n_; ++o)
                if (depth_[o] == d) order_.push_back(static_cast<std::int64_t>(o));
        // Private-type prefix map (ld6_benchmark.type_prefix; the identity for card games).
        prefix_.resize(2 * n_ * c_);
        const auto radix = static_cast<std::size_t>(type_radix(game.rules()));
        for (std::size_t o = 0; o < n_; ++o)
            for (std::size_t s = 0; s < 2; ++s) {
                const std::int64_t prev = parent_[2 * o];
                std::int64_t grow = 0;
                if (prev >= 0 && model != BeliefModel::matrix) {
                    grow = rolls_[2 * o + s] - rolls_[2 * static_cast<std::size_t>(prev) + s];
                    if (grow != 0 && grow != 1) throw std::logic_error("a public edge adds at most one private digit");
                }
                for (std::size_t k = 0; k < c_; ++k)
                    prefix_[(2 * o + s) * c_ + k] = static_cast<std::int64_t>(grow ? k / radix : k);
            }
        if constexpr (model == BeliefModel::factored) {
            factor0_.resize(n_ * c_);
            factor1_.resize(n_ * c_);
            for (std::size_t o = 0; o < n_; ++o) {
                const double* x = chance_.data() + o * cc;
                for (std::size_t j = 0; j < c_; ++j) factor0_[o * c_ + j] = pairwise_sum(x + j * c_, c_);
                for (std::size_t k = 0; k < c_; ++k) {
                    double column = x[k];
                    for (std::size_t j = 1; j < c_; ++j) column += x[j * c_ + k];
                    factor1_[o * c_ + k] = column / total_[o];
                }
            }
        }
        mask_.assign(n_ * 2 * c_ * (w_ + 1), 0);
        for (std::size_t o = 0; o < n_; ++o)
            for (std::size_t s = 0; s < 2; ++s)
                for (std::size_t k = 0; k < ntypes_; ++k) {
                    std::uint8_t* m = mask_.data() + ((o * 2 + s) * c_ + k) * (w_ + 1);
                    m[0] = 1;
                    if (static_cast<std::size_t>(seat_[o]) == s)
                        for (std::size_t a = 0; a < w_; ++a) m[a + 1] = legal_[o * w_ + a];
                }
    }

    std::size_t observations() const noexcept { return n_; }
    std::size_t channels() const noexcept { return c_; }
    std::size_t width() const noexcept { return w_; }
    std::size_t ntypes() const noexcept { return ntypes_; }
    double scale() const noexcept { return scale_; }
    const std::vector<std::int64_t>& seat() const noexcept { return seat_; }
    const std::vector<std::uint8_t>& legal() const noexcept { return legal_; }
    const std::vector<double>& chance() const noexcept { return chance_; }
    const std::vector<double>& prior() const noexcept { return prior_; }
    const std::vector<std::int64_t>& parent() const noexcept { return parent_; }
    const std::vector<std::int64_t>& depth() const noexcept { return depth_; }
    const std::vector<std::int64_t>& type_prefix() const noexcept { return prefix_; }
    const std::vector<double>& factor0() const noexcept { return factor0_; }
    const std::vector<double>& factor1() const noexcept { return factor1_; }
    const std::vector<std::uint8_t>& cfv_mask() const noexcept { return mask_; }
    std::size_t bytes() const noexcept {
        return (chance_.size() + prior_.size() + factor0_.size() + factor1_.size() + total_.size()) * sizeof(double) +
               (seat_.size() + parent_.size() + depth_.size() + prefix_.size() + rolls_.size() + order_.size()) *
                   sizeof(std::int64_t) +
               row_of_.size() * sizeof(std::int32_t) + legal_.size() + mask_.size();
    }

    // Benchmark.inputs / LD6Benchmark.inputs: reach [N, 2, C].
    void inputs(const double* p, double* reach) const noexcept {
        for (std::size_t k = 0; k < n_ * 2 * c_; ++k) reach[k] = 1.;
        for (const std::int64_t obs : order_) {
            const auto o = static_cast<std::size_t>(obs);
            const std::int64_t previous = parent_[2 * o];
            if (previous < 0) continue;
            const auto prev = static_cast<std::size_t>(previous);
            const auto action = static_cast<std::size_t>(parent_[2 * o + 1]);
            for (std::size_t s = 0; s < 2; ++s) {
                const std::int64_t* pre = prefix_.data() + (2 * o + s) * c_;
                for (std::size_t k = 0; k < c_; ++k)
                    reach[(2 * o + s) * c_ + k] = reach[(2 * prev + s) * c_ + static_cast<std::size_t>(pre[k])];
            }
            const auto actor = static_cast<std::size_t>(seat_[prev]);
            const std::int64_t* pre = prefix_.data() + (2 * o + actor) * c_;
            for (std::size_t k = 0; k < c_; ++k) {
                const std::int32_t row = row_of_[prev * c_ + static_cast<std::size_t>(pre[k])];
                const double dense = row < 0 ? 0. : p[static_cast<std::size_t>(row) * w_ + action];
                reach[(2 * o + actor) * c_ + k] *= dense;
            }
        }
    }

    // Benchmark.posterior: joint [N, C*C] and total [N].
    void posterior(const double* reach, double* joint, double* total) const noexcept {
        const std::size_t cc = c_ * c_;
        std::vector<double> mass(cc);
        for (std::size_t o = 0; o < n_; ++o) {
            const double* r0 = reach + (2 * o) * c_;
            const double* r1 = reach + (2 * o + 1) * c_;
            for (std::size_t j = 0; j < c_; ++j)
                for (std::size_t k = 0; k < c_; ++k) mass[j * c_ + k] = chance_[o * cc + j * c_ + k] * r0[j] * r1[k];
            total[o] = pairwise_sum(mass.data(), cc);
            for (std::size_t x = 0; x < cc; ++x)
                joint[o * cc + x] = total[o] > 0. ? mass[x] / total[o] : prior_[o * cc + x];
        }
    }

    // LD6Benchmark.posterior_factors: b0, b1 [N, C] and possible [N].
    void posterior_factors(const double* reach, double* b0, double* b1, std::uint8_t* possible) const {
        if constexpr (model != BeliefModel::factored) throw std::logic_error("posterior factors need independent chance");
        std::vector<double> m(c_);
        std::vector<std::uint8_t> positive(2 * n_);
        double* out[2] = {b0, b1};
        const std::vector<double>* factors[2] = {&factor0_, &factor1_};
        for (std::size_t s = 0; s < 2; ++s)
            for (std::size_t o = 0; o < n_; ++o) {
                for (std::size_t k = 0; k < c_; ++k) m[k] = (*factors[s])[o * c_ + k] * reach[(2 * o + s) * c_ + k];
                const double t = pairwise_sum(m.data(), c_);
                positive[2 * o + s] = t > 0.;
                for (std::size_t k = 0; k < c_; ++k) out[s][o * c_ + k] = t > 0. ? m[k] / t : 0.;
            }
        for (std::size_t o = 0; o < n_; ++o) {
            possible[o] = positive[2 * o] && positive[2 * o + 1];
            if (!possible[o])
                for (std::size_t k = 0; k < c_; ++k) b0[o * c_ + k] = b1[o * c_ + k] = 0.;
        }
    }

    // Decision histories (history preorder index, obs, type0, type1) for the materialized kernels.
    std::vector<DecisionRecord> decision_records() const {
        std::vector<DecisionRecord> records;
        std::int64_t counter = 0;
        auto visit = [&](auto&& self, const Ctx& ctx) -> void {
            const std::int64_t h = counter++;
            const int actor = R::actor(ctx.state);
            if (actor == terminal_actor) return;
            if (actor >= 0) {
                const auto [a, b] = types(ctx);
                records.push_back({h, game_->observation(ctx), a, b});
            }
            EdgeBuffer<R> edges;
            game_->expand(ctx, edges);
            const std::int32_t info = actor >= 0 ? game_->info(ctx) : -1;
            for (std::size_t a = 0; a < edges.size(); ++a)
                self(self, game_->child(ctx, static_cast<int>(a), edges[a], actor, info));
        };
        visit(visit, game_->root());
        return records;
    }

    std::array<std::int64_t, 2> types(const Ctx& ctx) const noexcept {
        if constexpr (model == BeliefModel::matrix) return {0, 0};
        else return {R::channel(ctx.state, 0), R::channel(ctx.state, 1)};
    }

    // Shared accumulator of one decision history (belief_bootstrap_game.collect order).
    struct Accumulator {
        const PublicBeliefs* pb;
        const double* joint;  // joint [N, C*C] or nullptr
        const double* b0;     // factors or nullptr
        const double* b1;
        TargetArrays* out;
        void operator()(std::int64_t obs, std::int64_t a, std::int64_t b, double chance, double r0, double r1,
                        double v, const double* children, std::size_t n) const noexcept {
            const std::size_t c = pb->c_, w1 = pb->w_ + 1;
            const auto o = static_cast<std::size_t>(obs);
            if constexpr (model == BeliefModel::matrix) {
                const double weight = obs != 0 ? chance * r0 * r1 : 1.;
                out->value[o] += weight * v;
            } else if constexpr (model == BeliefModel::joint) {
                out->value[o] += joint[o * c * c + c * static_cast<std::size_t>(a) + static_cast<std::size_t>(b)] * v;
            } else {
                out->value[o] += b0[o * c + static_cast<std::size_t>(a)] * b1[o * c + static_cast<std::size_t>(b)] * v;
            }
            for (std::size_t s = 0; s < 2; ++s) {
                const auto i = static_cast<std::size_t>(s == 0 ? a : b);
                const double m = chance * (s == 0 ? r1 : r0);
                const double sign = static_cast<double>(1 - 2 * static_cast<int>(s));
                out->opponent_mass[(o * 2 + s) * c + i] += m;
                double* cfv = out->cfv.data() + ((o * 2 + s) * c + i) * w1;
                cfv[0] += m * sign * v;
                if (static_cast<std::size_t>(pb->seat_[o]) == s)
                    for (std::size_t move = 0; move < n; ++move) cfv[move + 1] += m * sign * children[move];
            }
        }
    };

    // Benchmark.targets (procedural traversal; ProceduralBenchmark order).
    TargetArrays targets_procedural(const double* p, const double* reach) const {
        TargetArrays out = prepare(reach);
        Accumulator acc = accumulator(out);
        const double units = game_->rules().units();
        auto visit = [&](auto&& self, const Ctx& ctx, double r0, double r1) -> double {
            const int actor = R::actor(ctx.state);
            if (actor == terminal_actor) return R::payoff(ctx.state) / units;
            const std::int32_t info = actor >= 0 ? game_->info(ctx) : -1;
            EdgeBuffer<R> edges;
            game_->expand(ctx, edges);
            std::array<double, R::max_edges> children;
            double value = 0.;
            for (std::size_t a = 0; a < edges.size(); ++a) {
                const Ctx child = game_->child(ctx, static_cast<int>(a), edges[a], actor, info);
                double prob, v;
                if (actor == chance_actor) {
                    prob = child.chance / ctx.chance;
                    v = self(self, child, r0, r1);
                } else {
                    prob = p[static_cast<std::size_t>(info) * w_ + a];
                    v = self(self, child, actor == 0 ? r0 * prob : r0, actor == 1 ? r1 * prob : r1);
                }
                value += prob * v;
                children[a] = v;
            }
            if (actor >= 0) {
                // Histories of one public state are never nested, so post-order accumulation
                // preserves the per-entry preorder of the materialized collect.
                const auto [a, b] = types(ctx);
                acc(game_->observation(ctx), a, b, ctx.chance, r0, r1, value, children.data(), edges.size());
            }
            return value;
        };
        visit(visit, game_->root(), 1., 1.);
        finish(out);
        return out;
    }

    // Benchmark.targets / LD6Benchmark.targets on materialized arrays.
    TargetArrays targets_materialized(Materialized<R>& kernels, const std::vector<DecisionRecord>& records,
                                      const double* p, const double* reach) const {
        TargetArrays out = prepare(reach);
        Accumulator acc = accumulator(out);
        kernels.forward(p);
        kernels.history_values(p);
        const auto& t = kernels.arrays();
        const auto& r = kernels.reach();
        const auto& v = kernels.values();
        std::array<double, R::max_edges> children;
        for (const auto& rec : records) {
            const auto h = static_cast<std::size_t>(rec.history);
            std::size_t n = 0;
            for (; n < t.degree; ++n) {
                const std::int32_t c = t.children[h * t.degree + n];
                if (c < 0) break;
                children[n] = v[static_cast<std::size_t>(c)];
            }
            acc(rec.obs, rec.a, rec.b, t.chance[h], r[2 * h], r[2 * h + 1], v[h], children.data(), n);
        }
        finish(out);
        return out;
    }

private:
    TargetArrays prepare(const double* reach) const {
        TargetArrays out;
        const std::size_t cc = c_ * c_, big = n_ * 2 * c_ * (w_ + 1);
        out.reachable.resize(n_);
        out.weight.resize(n_);
        if constexpr (model == BeliefModel::factored) {
            beliefs0_.resize(n_ * c_);
            beliefs1_.resize(n_ * c_);
            posterior_factors(reach, beliefs0_.data(), beliefs1_.data(), out.reachable.data());
            for (std::size_t o = 0; o < n_; ++o) out.weight[o] = static_cast<double>(out.reachable[o]);
        } else {
            out.joint.resize(n_ * cc);
            posterior(reach, out.joint.data(), out.weight.data());
            out.fallback = prior_;
            for (std::size_t o = 0; o < n_; ++o) out.reachable[o] = out.weight[o] > 0.;
        }
        out.value.assign(n_, 0.);
        out.cfv.assign(big, 0.);
        out.opponent_mass.assign(n_ * 2 * c_, 0.);
        return out;
    }

    Accumulator accumulator(TargetArrays& out) const noexcept {
        if constexpr (model == BeliefModel::factored) return {this, nullptr, beliefs0_.data(), beliefs1_.data(), &out};
        else return {this, out.joint.data(), nullptr, nullptr, &out};
    }

    void finish(TargetArrays& out) const {
        const std::size_t w1 = w_ + 1;
        out.conditional.assign(out.cfv.size(), 0.);
        for (std::size_t k = 0; k < out.opponent_mass.size(); ++k) {
            const double m = out.opponent_mass[k];
            for (std::size_t a = 0; a < w1; ++a)
                if (m > 0.) out.conditional[k * w1 + a] = out.cfv[k * w1 + a] / m;
        }
        for (auto& x : out.value) x /= scale_;
        for (auto& x : out.cfv) x /= scale_;
        for (auto& x : out.conditional) x /= scale_;
    }

    void walk(const Ctx& ctx, Sequence previous, std::int64_t depth) {
        const int actor = R::actor(ctx.state);
        if (actor == terminal_actor) {
            const double v = std::abs(R::payoff(ctx.state) / game_->rules().units());
            scale_ = v > scale_ ? v : scale_;
            return;
        }
        std::int32_t obs = -1;
        if (actor >= 0) {
            obs = game_->observation(ctx);
            const auto o = static_cast<std::size_t>(obs);
            const auto [a, b] = types(ctx);
            if constexpr (model == BeliefModel::matrix) {
                chance_[o * c_ * c_] = 1.;
            } else {
                chance_[o * c_ * c_ + static_cast<std::size_t>(a) * c_ + static_cast<std::size_t>(b)] += ctx.chance;
                parent_[2 * o] = previous.info;
                parent_[2 * o + 1] = previous.action;
                depth_[o] = depth;
                for (int s = 0; s < 2; ++s) {
                    const int length = private_length(game_->rules(), ctx.state, s);
                    auto& slot = rolls_[2 * o + static_cast<std::size_t>(s)];
                    if (slot >= 0 && slot != length) throw std::logic_error("private length inconsistent with the public state");
                    slot = length;
                }
            }
        }
        EdgeBuffer<R> edges;
        game_->expand(ctx, edges);
        const std::int32_t info = actor >= 0 ? game_->info(ctx) : -1;
        for (std::size_t a = 0; a < edges.size(); ++a)
            walk(game_->child(ctx, static_cast<int>(a), edges[a], actor, info),
                 actor >= 0 ? Sequence{obs, static_cast<std::int32_t>(a)} : previous, depth + (actor >= 0));
    }

    const Game* game_;
    std::size_t n_ = 0, c_ = 0, w_ = 0, ntypes_ = 0;
    double scale_ = 1.;
    std::vector<std::int64_t> seat_;
    std::vector<std::uint8_t> legal_;
    std::vector<std::int32_t> row_of_;
    std::vector<double> chance_, prior_, total_, factor0_, factor1_;
    std::vector<std::int64_t> parent_, depth_, rolls_, prefix_, order_;
    std::vector<std::uint8_t> mask_;
    mutable std::vector<double> beliefs0_, beliefs1_;
};

}  // namespace negamix
