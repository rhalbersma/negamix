// SPDX-License-Identifier: BSL-1.0
// S8c, second design: streaming exact acceptance that never stores hidden histories.
//
// The first streaming check (streaming_check.hpp) holds every hidden history of each public state on the current path,
// because a best response aggregates all histories of an information set. Measured on LD6, that is 46,656 histories
// per public state and about 20x MORE memory than the pinned materialized check: depth-first order alone does not
// bound memory by the path (tests/test_streaming_memory.cpp).
//
// This design stores no histories. It keeps, per public state on the current path, only
//   * the generated policy rows of that public state (its information sets x width), released on return;
//   * per action, the children's values aggregated by private channel (2 x channels doubles): the belief-sized summary
//     that is all an ancestor's best response needs, because channels only refine along a path (perfect recall) and
//     every ancestor information set is a union of descendant channels;
//   * a channel map to the parent public state's channels.
// Hidden histories are regenerated on demand (RECOMPUTATION): each public state's histories are replayed from the
// boundary's root histories along the public path, with own reaches from the policy rows held on the path. Time grows
// with depth x histories per state; memory is O(depth x (rows of one public state x width + actions x channels)).
// Values, masses and the gap are those of the pinned exact check (tested to 1e-12).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <negamix_ext/search/streaming_check.hpp>

namespace negamix::ext::search {

template <GameRules R>
class StreamingReplay {
public:
    using Game = ImplicitGame<R>;
    using Ctx = typename Game::Ctx;

    StreamingReplay(const Game& game, const negamix::search::BoundaryState& state, std::span<const Ctx> contexts)
        : game_(&game), state_(&state), contexts_(contexts), units_(game.rules().units()),
          width_(static_cast<std::size_t>(game.width())), channels_(static_cast<std::size_t>(game.channels())) {}

    StreamingResult run(const double* x0, const double* x1, const Generator& generator) {
        RangedGenerator ranged = [&](std::int32_t, std::span<const double>, std::span<const double>,
                                     std::span<const std::int32_t> rows, double* out) { generator(rows, out); };
        return run(x0, x1, ranged);
    }

    StreamingResult run(const double* x0, const double* x1, const RangedGenerator& generator) {
        Meter m;
        Meter* saved = meter;
        meter = &m;
        StreamingResult out;
        {
            generator_ = &generator;
            result_ = &out;
            x_[0] = x0;
            x_[1] = x1;
            path_.clear();
            path_.push_back(Level{});
            Vec<double> g0(channels_, 0.), g1(channels_, 0.);
            visit(0, g0, g1);  // grouped by the root's channels (the boundary types)
            const auto& b = *state_;
            double numerator = 0., denominator = 0.;
            for (int s = 0; s < 2; ++s) {
                out.values[s].assign(static_cast<std::size_t>(b.types[s]), 0.);
                out.mass[s].assign(static_cast<std::size_t>(b.types[s]), 0.);
            }
            for (std::size_t h = 0; h < b.histories(); ++h) {
                const auto t0 = static_cast<std::size_t>(b.history_type[0][h]);
                const auto t1 = static_cast<std::size_t>(b.history_type[1][h]);
                out.mass[0][t0] += b.chance[h] * x1[t1];
                out.mass[1][t1] += b.chance[h] * x0[t0];
                denominator += b.chance[h] * x0[t0] * x1[t1];
            }
            for (int s = 0; s < 2; ++s)
                for (std::int32_t t = 0; t < b.types[s]; ++t) {
                    const auto ch = static_cast<std::size_t>(b.channel_of_type[s][static_cast<std::size_t>(t)]);
                    const double v = (s == 0 ? g0 : g1)[ch];
                    numerator += x_[s][t] * v;
                    out.values[s][static_cast<std::size_t>(t)] =
                        out.mass[s][static_cast<std::size_t>(t)] > 0. ? v / out.mass[s][static_cast<std::size_t>(t)] : 0.;
                }
            out.gap = denominator > 0. ? numerator / denominator : std::numeric_limits<double>::quiet_NaN();
            path_ = Vec<Level>();
        }
        out.peak_bytes = m.peak;
        out.allocations = m.allocations;
        meter = saved;
        return out;
    }

private:
    struct Level {
        int edge = -1;              // how this public state is entered from the previous one: action index, or
        bool symbol = false;        //   public chance symbol (edge lists can differ between histories)
        Vec<std::int32_t> rows{};   // information sets of the public state (sorted), if a decision state
        Vec<double> policy{};       // their generated policy rows
    };
    struct Emitted {
        Ctx ctx;
        double chance, w0, w1;
        int parent[2];  // channels at the node from which the history entered this public state
    };

    double probability(std::size_t level, std::int32_t row, int action) const {
        const auto& L = path_[level];
        const auto it = std::lower_bound(L.rows.begin(), L.rows.end(), row);
        return L.policy[static_cast<std::size_t>(it - L.rows.begin()) * width_ + static_cast<std::size_t>(action)];
    }

    // public chance states stop the replay at their chance histories; private chance is resolved inside a state
    bool public_chance(const Ctx& ctx) const {
        EdgeBuffer<R> edges;
        game_->expand(ctx, edges);
        return !edges.empty() && edges[0].symbol >= 0;
    }

    // Every hidden history of public state path_[level], regenerated from the boundary's root histories.
    template <class F>
    void replay(std::size_t level, F&& emit) {
        const auto& b = *state_;
        for (std::size_t h = 0; h < b.histories(); ++h) {
            const Ctx& root = contexts_[h];
            walk(root, 0, level, b.chance[h], x_[0][b.history_type[0][h]], x_[1][b.history_type[1][h]],
                 {R::channel(root.state, 0), R::channel(root.state, 1)}, emit);
        }
    }

    template <class F>
    void walk(const Ctx& ctx, std::size_t d, std::size_t level, double c, double w0, double w1, std::array<int, 2> from,
              F& emit) {
        const int actor = R::actor(ctx.state);
        const bool stop = actor != chance_actor || public_chance(ctx);   // the node that represents level d
        if (stop && d == level) {
            ++result_->histories;
            emit(Emitted{ctx, c, w0, w1, {from[0], from[1]}});
            return;
        }
        if (actor == terminal_actor) return;
        EdgeBuffer<R> edges;
        game_->expand(ctx, edges);
        const std::int32_t info = actor >= 0 ? game_->info(ctx) : -1;
        for (std::size_t a = 0; a < edges.size(); ++a) {
            std::size_t next = d;
            if (stop) {   // leave level d by the edge that enters level d + 1 (decision action, or public symbol)
                const Level& to = path_[d + 1];
                if (to.symbol ? edges[a].symbol != to.edge : static_cast<int>(a) != to.edge) continue;
                next = d + 1;
            }
            const Ctx child = game_->child(ctx, static_cast<int>(a), edges[a], actor, info);
            double v0 = w0, v1 = w1, cc = c;
            if (actor == chance_actor) cc *= edges[a].probability;
            else (actor == 0 ? v0 : v1) *= probability(d, info, static_cast<int>(a));
            std::array<int, 2> f = from;
            if (next == level && d + 1 == level) f = {R::channel(ctx.state, 0), R::channel(ctx.state, 1)};
            walk(child, next, level, cc, v0, v1, f, emit);
        }
    }

    // Values of public state path_[level], aggregated into the caller's channels: g0 (seat-0 best-response
    // counterfactual values) and g1 (seat 1), both indexed by the channel at the node the history came from.
    void visit(std::size_t level, Vec<double>& g0, Vec<double>& g1) {
        ++result_->public_states;
        Vec<int> parent0(channels_, -1), parent1(channels_, -1);
        int kind = 2;  // -1 terminal, -2 public chance, >= 0 decision seat
        std::size_t count = 0;
        Ctx sample{};
        Vec<std::int32_t> row_of(channels_, -1);            // information set per actor channel (no per-history storage)
        Vec<double> t0(channels_, 0.), t1(channels_, 0.);  // terminal values by this state's channels
        Vec<int> symbols;                                    // public chance symbols present (union over histories)
        Vec<double> reach0(channels_, 0.), reach1(channels_, 0.);  // own reach per channel at this public state
        replay(level, [&](const Emitted& e) {
            const int a = R::actor(e.ctx.state);
            const int k = a == chance_actor ? -2 : a;
            if (count == 0) {
                kind = k;
                sample = e.ctx;
            } else if (k != kind) {
                throw std::logic_error("a public state mixes terminal, chance and decision histories");
            }
            ++count;
            const auto c0 = static_cast<std::size_t>(R::channel(e.ctx.state, 0));
            const auto c1 = static_cast<std::size_t>(R::channel(e.ctx.state, 1));
            parent0[c0] = e.parent[0];
            parent1[c1] = e.parent[1];
            if (k == -2) {
                EdgeBuffer<R> edges;
                game_->expand(e.ctx, edges);
                for (const auto& edge : edges)
                    if (std::find(symbols.begin(), symbols.end(), edge.symbol) == symbols.end()) symbols.push_back(edge.symbol);
            }
            if (k == terminal_actor) {
                const double u = R::payoff(e.ctx.state) / units_;
                t0[c0] += u * e.chance * e.w1;
                t1[c1] -= u * e.chance * e.w0;
            } else if (k >= 0) {
                row_of[static_cast<std::size_t>(R::channel(e.ctx.state, k))] = game_->info(e.ctx);
                reach0[c0] = e.w0;
                reach1[c1] = e.w1;
            }
        });
        result_->max_histories_per_state = std::max(result_->max_histories_per_state, count);
        Vec<double> own0(channels_, 0.), own1(channels_, 0.);
        if (count == 0) return;
        if (kind == terminal_actor) {
            own0.swap(t0);
            own1.swap(t1);
        } else {
            EdgeBuffer<R> edges;
            game_->expand(sample, edges);
            std::sort(symbols.begin(), symbols.end());
            const std::size_t actions = kind >= 0 ? edges.size() : symbols.size();
            if (kind >= 0) {
                Vec<std::int32_t> rows;
                for (const auto r : row_of)
                    if (r >= 0) rows.push_back(r);
                std::sort(rows.begin(), rows.end());
                path_[level].rows = rows;
                path_[level].policy.assign(rows.size() * width_, 0.);
                (*generator_)(game_->observation(sample), std::span<const double>(reach0.data(), reach0.size()),
                              std::span<const double>(reach1.data(), reach1.size()),
                              std::span<const std::int32_t>(rows.data(), rows.size()), path_[level].policy.data());
                result_->rows_generated += rows.size();
                result_->max_rows_live = std::max(result_->max_rows_live, rows.size());
                for (std::size_t r = 0; r < rows.size(); ++r) normalize(path_[level].policy.data() + r * width_, game_->counts()[rows[r]]);
            }
            Vec<double> child0(actions * channels_, 0.), child1(actions * channels_, 0.);
            for (std::size_t a = 0; a < actions; ++a) {
                path_.push_back(kind >= 0 ? Level{static_cast<int>(a), false} : Level{symbols[a], true});
                Vec<double> c0(channels_, 0.), c1(channels_, 0.);
                visit(level + 1, c0, c1);
                path_.pop_back();
                std::copy(c0.begin(), c0.end(), child0.begin() + static_cast<std::ptrdiff_t>(a * channels_));
                std::copy(c1.begin(), c1.end(), child1.begin() + static_cast<std::ptrdiff_t>(a * channels_));
            }
            for (std::size_t ch = 0; ch < channels_; ++ch) {
                double s0 = 0., s1 = 0.;
                for (std::size_t a = 0; a < actions; ++a) {
                    s0 += child0[a * channels_ + ch];
                    s1 += child1[a * channels_ + ch];
                }
                own0[ch] = s0;
                own1[ch] = s1;
            }
            if (kind >= 0) {  // the actor best-responds per channel (= information set of this public state)
                Vec<double>& own = kind == 0 ? own0 : own1;
                const Vec<double>& child = kind == 0 ? child0 : child1;
                for (std::size_t ch = 0; ch < channels_; ++ch) {
                    double best = -std::numeric_limits<double>::infinity();
                    bool any = false;
                    for (std::size_t a = 0; a < actions; ++a) {
                        best = std::max(best, child[a * channels_ + ch]);
                        any = true;
                    }
                    own[ch] = any ? best : 0.;
                }
            }
            path_[level].rows = Vec<std::int32_t>();
            path_[level].policy = Vec<double>();
        }
        for (std::size_t ch = 0; ch < channels_; ++ch) {
            if (parent0[ch] >= 0) g0[static_cast<std::size_t>(parent0[ch])] += own0[ch];
            if (parent1[ch] >= 0) g1[static_cast<std::size_t>(parent1[ch])] += own1[ch];
        }
    }

    void normalize(double* p, std::int64_t count) const noexcept {
        const auto n = static_cast<std::size_t>(count);
        double total = 0.;
        for (std::size_t a = 0; a < width_; ++a) {
            p[a] = a < n ? std::max(0., p[a]) : 0.;
            total += p[a];
        }
        for (std::size_t a = 0; a < n; ++a) p[a] = total > 0. ? p[a] / total : 1. / static_cast<double>(n);
    }

    const Game* game_;
    const negamix::search::BoundaryState* state_;
    std::span<const Ctx> contexts_;
    double units_;
    std::size_t width_, channels_;
    const double* x_[2] = {nullptr, nullptr};
    Vec<Level> path_;
    const RangedGenerator* generator_ = nullptr;
    StreamingResult* result_ = nullptr;
};

}  // namespace negamix::ext::search
