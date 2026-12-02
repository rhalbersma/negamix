// SPDX-License-Identifier: BSL-1.0
// Counterfactual-value backups over a search forest, procedural (regenerated) and materialized (stored).
//
// Both follow the arithmetic of procedural.hpp / materialized.hpp operation by operation, so that a
// full-depth single-root forest reproduces the #73 backend bitwise and the two topologies agree bitwise:
//   * node value: slot-order sum of probability * child value; chance probability child.chance / ctx.chance;
//   * seat-i counterfactual value: q[I, a] += ((1 - 2i) * c(h)) * x_{-i}(h) * v(child), in reverse preorder
//     (procedural: actions and roots visited in reverse order, additions in post-order);
//   * a cut decision history returns its flattened leaf value (player-0 units, supplied per seat update);
//   * roots start with entry reaches (x_0, x_1) = entry[2 r], entry[2 r + 1] (1 when entry is null).
// Typed best responses (`typed_best_response`) pool terminal coefficients of seat i by its last own
// sequence inside the forest, or by the root's entry type if seat i has not acted below the root, then
// reduce local rows in reverse with the max over legal actions (generic_neural_tree.best_responses order).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "forest.hpp"

namespace negamix::search {

// Own realization reach along local parent sequences (an entry sequence counts as 1).
inline void own_reach(const std::vector<Sequence>& parents, const double* p, std::size_t width, double* own) noexcept {
    for (std::size_t i = 0; i < parents.size(); ++i) {
        const Sequence s = parents[i];
        own[i] = s.info >= 0 ? own[static_cast<std::size_t>(s.info)] *
                                   p[static_cast<std::size_t>(s.info) * width + static_cast<std::size_t>(s.action)]
                             : 1.;
    }
}

inline void realization_weights(const double* p, const double* own, std::size_t rows, std::size_t width,
                                double* weighted) noexcept {
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t a = 0; a < width; ++a) weighted[i * width + a] = p[i * width + a] * own[i];
}

// Reverse reduction of pooled sequence rewards [rows x width] into entry-type values.
inline void reduce_typed(const std::vector<std::int64_t>& counts, const std::vector<std::int64_t>& seats,
                         const std::vector<Sequence>& parents, const std::vector<std::int32_t>& entry_type, int seat,
                         std::size_t width, double* rewards, double* out) noexcept {
    for (std::size_t i = counts.size(); i-- > 0;) {
        if (seats[i] != seat) continue;
        const double* row = rewards + i * width;
        double v = row[0];
        for (std::int64_t a = 1; a < counts[i]; ++a) v = row[a] > v ? row[a] : v;
        const Sequence s = parents[i];
        if (s.info < 0) out[static_cast<std::size_t>(entry_type[i])] += v;
        else rewards[static_cast<std::size_t>(s.info) * width + static_cast<std::size_t>(s.action)] += v;
    }
}

template <GameRules R>
class ProceduralBackup {
public:
    using Game = ImplicitGame<R>;
    using Ctx = typename Game::Ctx;
    static constexpr bool materialized = false;

    explicit ProceduralBackup(const Forest<R>& forest) : f_(&forest) {
        rewards_.resize(forest.rows() * static_cast<std::size_t>(forest.width()));
    }

    // Seat counterfactual values into q (local [rows x width], overwritten); returns root 0's value.
    double seat_values(const double* p, int seat, const double* leaf, const double* entry, double* q) {
        std::fill(q, q + f_->rows() * w(), 0.);
        p_ = p;
        q_ = q;
        leaf_ = leaf;
        seat_ = seat;
        double value = 0.;
        const auto& roots = f_->roots();
        for (std::size_t r = roots.size(); r-- > 0;)
            value = visit(roots[r].ctx, entry ? entry[2 * r] : 1., entry ? entry[2 * r + 1] : 1.);
        return value;
    }

    // Player-0 value of every root under p (out[roots]).
    void root_values(const double* p, const double* leaf, double* out) {
        p_ = p;
        q_ = nullptr;
        leaf_ = leaf;
        seat_ = -1;
        const auto& roots = f_->roots();
        for (std::size_t r = 0; r < roots.size(); ++r) out[r] = visit(roots[r].ctx, 1., 1.);
    }

    // Typed best-response values of `seat` against p (out[types], overwritten). Uncut forests only.
    void typed_best_response(const double* p, int seat, const double* entry, double* out, std::size_t types) {
        std::fill(out, out + types, 0.);
        std::fill(rewards_.begin(), rewards_.end(), 0.);
        p_ = p;
        seat_ = seat;
        out_ = out;
        const auto& roots = f_->roots();
        for (std::size_t r = 0; r < roots.size(); ++r)
            terminals(roots[r].ctx, entry ? entry[2 * r] : 1., entry ? entry[2 * r + 1] : 1., roots[r].type[seat]);
        reduce_typed(f_->counts(), f_->seats(), f_->parents(), f_->entry_type(), seat, w(), rewards_.data(), out);
    }

    std::uint64_t visits() const noexcept { return visits_; }
    std::size_t topology_bytes() const noexcept { return 0; }
    std::size_t scratch_bytes() const noexcept { return rewards_.capacity() * sizeof(double); }
    const Forest<R>& forest() const noexcept { return *f_; }

private:
    std::size_t w() const noexcept { return static_cast<std::size_t>(f_->width()); }

    double visit(const Ctx& ctx, double r0, double r1) {
        ++visits_;
        const Game& game = f_->game();
        const int actor = R::actor(ctx.state);
        if (actor == terminal_actor) return R::payoff(ctx.state) / game.rules().units();
        if (actor >= 0 && f_->cut(ctx.pnode)) return leaf_[f_->leaf(ctx)];
        const std::int32_t info = actor >= 0 ? game.info(ctx) : -1;
        const std::int32_t local = actor >= 0 ? f_->local_of()[static_cast<std::size_t>(info)] : -1;
        EdgeBuffer<R> edges;
        game.expand(ctx, edges);
        const std::size_t n = edges.size();
        std::array<double, R::max_edges> contributions;
        const std::size_t width = w();
        for (std::size_t a = n; a-- > 0;) {
            const Ctx child = game.child(ctx, static_cast<int>(a), edges[a], actor, info);
            double probability, value;
            if (actor == chance_actor) {
                probability = child.chance / ctx.chance;
                value = visit(child, r0, r1);
            } else {
                probability = p_[static_cast<std::size_t>(local) * width + a];
                if (actor == 0) value = visit(child, r0 * probability, r1);
                else value = visit(child, r0, r1 * probability);
                if (actor == seat_) {
                    const double other = seat_ == 0 ? r1 : r0;
                    q_[static_cast<std::size_t>(local) * width + a] +=
                        static_cast<double>(1 - 2 * seat_) * ctx.chance * other * value;
                }
            }
            contributions[a] = probability * value;
        }
        double total = 0.;
        for (std::size_t a = 0; a < n; ++a) total += contributions[a];
        return total;
    }

    void terminals(const Ctx& ctx, double r0, double r1, std::int32_t type) {
        ++visits_;
        const Game& game = f_->game();
        const int actor = R::actor(ctx.state);
        const std::size_t width = w();
        if (actor == terminal_actor) {
            const double payoff = R::payoff(ctx.state) / game.rules().units();
            const double other = seat_ == 0 ? r1 : r0;
            const double contribution = static_cast<double>(1 - 2 * seat_) * ctx.chance * other * payoff;
            const Sequence s = ctx.seq[seat_];
            const std::int32_t local = s.info >= 0 ? f_->local_of()[static_cast<std::size_t>(s.info)] : -1;
            if (local < 0) out_[static_cast<std::size_t>(type)] += contribution;
            else rewards_[static_cast<std::size_t>(local) * width + static_cast<std::size_t>(s.action)] += contribution;
            return;
        }
        const std::int32_t info = actor >= 0 ? game.info(ctx) : -1;
        const std::int32_t local = actor >= 0 ? f_->local_of()[static_cast<std::size_t>(info)] : -1;
        EdgeBuffer<R> edges;
        game.expand(ctx, edges);
        for (std::size_t a = 0; a < edges.size(); ++a) {
            const Ctx child = game.child(ctx, static_cast<int>(a), edges[a], actor, info);
            if (actor == 0) terminals(child, r0 * p_[static_cast<std::size_t>(local) * width + a], r1, type);
            else if (actor == 1) terminals(child, r0, r1 * p_[static_cast<std::size_t>(local) * width + a], type);
            else terminals(child, r0, r1, type);
        }
    }

    const Forest<R>* f_;
    std::vector<double> rewards_;
    const double* p_ = nullptr;
    double* q_ = nullptr;
    const double* leaf_ = nullptr;
    double* out_ = nullptr;
    int seat_ = 0;
    std::uint64_t visits_ = 0;
};

template <GameRules R>
class MaterializedBackup {
public:
    using Game = ImplicitGame<R>;
    using Ctx = typename Game::Ctx;
    static constexpr bool materialized = true;

    explicit MaterializedBackup(const Forest<R>& forest) : f_(&forest) {
        build();
        reach_.resize(2 * histories());
        value_.resize(histories());
        rewards_.resize(forest.rows() * static_cast<std::size_t>(forest.width()));
    }

    std::size_t histories() const noexcept { return owners_.size(); }

    void forward(const double* p, const double* entry) noexcept {
        const std::size_t width = w();
        for (std::size_t r = 0; r < roots_.size(); ++r) {
            const auto h = static_cast<std::size_t>(roots_[r]);
            reach_[2 * h] = entry ? entry[2 * r] : 1.;
            reach_[2 * h + 1] = entry ? entry[2 * r + 1] : 1.;
        }
        for (std::size_t h = 0; h < histories(); ++h) {
            const int actor = owners_[h];
            if (actor < 0 && actor != chance_actor) continue;
            const std::int32_t* ch = children_.data() + h * degree_;
            for (std::size_t a = 0; a < degree_; ++a) {
                const std::int32_t c = ch[a];
                if (c < 0) break;
                const auto cc = static_cast<std::size_t>(c);
                reach_[2 * cc] = reach_[2 * h];
                reach_[2 * cc + 1] = reach_[2 * h + 1];
                if (actor >= 0)
                    reach_[2 * cc + static_cast<std::size_t>(actor)] *= p[static_cast<std::size_t>(info_[h]) * width + a];
            }
        }
    }

    double seat_values(const double* p, int seat, const double* leaf, const double* entry, double* q) noexcept {
        forward(p, entry);
        std::fill(q, q + f_->rows() * w(), 0.);
        evaluate(p, seat, leaf, q);
        return value_[static_cast<std::size_t>(roots_[0])];
    }

    void root_values(const double* p, const double* leaf, double* out) noexcept {
        evaluate(p, -1, leaf, nullptr);
        for (std::size_t r = 0; r < roots_.size(); ++r) out[r] = value_[static_cast<std::size_t>(roots_[r])];
    }

    void typed_best_response(const double* p, int seat, const double* entry, double* out, std::size_t types) noexcept {
        forward(p, entry);
        std::fill(out, out + types, 0.);
        std::fill(rewards_.begin(), rewards_.end(), 0.);
        const std::size_t width = w();
        for (std::size_t h = 0; h < histories(); ++h) {
            if (owners_[h] != terminal_actor) continue;
            const Sequence s = seq_[2 * h + static_cast<std::size_t>(seat)];
            const double val = static_cast<double>(1 - 2 * seat) * chance_[h] *
                               reach_[2 * h + static_cast<std::size_t>(1 - seat)] * payoff_[h];
            if (s.info < 0) out[static_cast<std::size_t>(root_type_[2 * h + static_cast<std::size_t>(seat)])] += val;
            else rewards_[static_cast<std::size_t>(s.info) * width + static_cast<std::size_t>(s.action)] += val;
        }
        reduce_typed(f_->counts(), f_->seats(), f_->parents(), f_->entry_type(), seat, width, rewards_.data(), out);
        visits_ += histories();
    }

    std::uint64_t visits() const noexcept { return visits_; }
    std::size_t topology_bytes() const noexcept {
        return children_.size() * sizeof(std::int32_t) + owners_.size() * sizeof(std::int8_t) +
               (info_.size() + leaf_.size() + roots_.size() + root_type_.size()) * sizeof(std::int32_t) +
               (chance_.size() + payoff_.size()) * sizeof(double) + seq_.size() * sizeof(Sequence);
    }
    std::size_t scratch_bytes() const noexcept {
        return (reach_.capacity() + value_.capacity() + rewards_.capacity()) * sizeof(double);
    }
    const Forest<R>& forest() const noexcept { return *f_; }

private:
    std::size_t w() const noexcept { return static_cast<std::size_t>(f_->width()); }

    void evaluate(const double* p, int seat, const double* leaf, double* q) noexcept {
        const std::size_t width = w();
        for (std::size_t h = histories(); h-- > 0;) {
            const int actor = owners_[h];
            if (actor == terminal_actor) {
                value_[h] = payoff_[h];
                continue;
            }
            if (actor == boundary_actor) {
                value_[h] = leaf[static_cast<std::size_t>(leaf_[h])];
                continue;
            }
            const std::int32_t* ch = children_.data() + h * degree_;
            const auto i = static_cast<std::size_t>(info_[h]);
            double total = 0.;
            for (std::size_t a = 0; a < degree_; ++a) {
                const std::int32_t c = ch[a];
                if (c < 0) break;
                const auto cc = static_cast<std::size_t>(c);
                if (actor == chance_actor) {
                    total += (chance_[cc] / chance_[h]) * value_[cc];
                } else {
                    total += p[i * width + a] * value_[cc];
                    if (actor == seat)
                        q[i * width + a] += static_cast<double>(1 - 2 * seat) * chance_[h] *
                                            reach_[2 * h + static_cast<std::size_t>(1 - seat)] * value_[cc];
                }
            }
            value_[h] = total;
        }
        visits_ += histories();
    }

    void build() {
        const Game& game = f_->game();
        const double units = game.rules().units();
        std::vector<std::array<std::int32_t, R::max_edges>> slots;
        std::vector<std::uint8_t> degrees;
        auto local = [&](Sequence s) {
            return s.info >= 0 && f_->local_of()[static_cast<std::size_t>(s.info)] >= 0
                       ? Sequence{f_->local_of()[static_cast<std::size_t>(s.info)], s.action}
                       : Sequence{};
        };
        auto walk = [&](auto&& self, const Ctx& ctx, const Root<R>& root) -> std::int32_t {
            const auto h = static_cast<std::int32_t>(owners_.size());
            int actor = R::actor(ctx.state);
            const bool cut = actor >= 0 && f_->cut(ctx.pnode);
            const std::int32_t row = actor >= 0 && !cut ? f_->local_of()[static_cast<std::size_t>(game.info(ctx))] : -1;
            owners_.push_back(static_cast<std::int8_t>(cut ? boundary_actor : actor));
            info_.push_back(row);
            leaf_.push_back(cut ? f_->leaf(ctx) : -1);
            chance_.push_back(ctx.chance);
            payoff_.push_back(actor == terminal_actor ? R::payoff(ctx.state) / units : 0. / units);
            seq_.push_back(local(ctx.seq[0]));
            seq_.push_back(local(ctx.seq[1]));
            root_type_.push_back(root.type[0]);
            root_type_.push_back(root.type[1]);
            slots.emplace_back();
            degrees.push_back(0);
            if (actor == terminal_actor || cut) return h;
            EdgeBuffer<R> edges;
            game.expand(ctx, edges);
            const std::int32_t info = actor >= 0 ? game.info(ctx) : -1;
            degrees[static_cast<std::size_t>(h)] = static_cast<std::uint8_t>(edges.size());
            for (std::size_t a = 0; a < edges.size(); ++a)
                slots[static_cast<std::size_t>(h)][a] =
                    self(self, game.child(ctx, static_cast<int>(a), edges[a], actor, info), root);
            return h;
        };
        for (const auto& root : f_->roots()) roots_.push_back(walk(walk, root.ctx, root));
        degree_ = std::max<std::size_t>(1, *std::max_element(degrees.begin(), degrees.end()));
        children_.assign(owners_.size() * degree_, -1);
        for (std::size_t h = 0; h < owners_.size(); ++h)
            for (std::size_t a = 0; a < degrees[h]; ++a) children_[h * degree_ + a] = slots[h][a];
    }

    const Forest<R>* f_;
    std::vector<std::int32_t> children_;
    std::vector<std::int8_t> owners_;
    std::vector<std::int32_t> info_, leaf_, roots_, root_type_;
    std::vector<double> chance_, payoff_;
    std::vector<Sequence> seq_;
    std::size_t degree_ = 1;
    std::vector<double> reach_, value_, rewards_;
    std::uint64_t visits_ = 0;
};

template <GameRules R, bool Materialized>
using Backup = std::conditional_t<Materialized, MaterializedBackup<R>, ProceduralBackup<R>>;

}  // namespace negamix::search
