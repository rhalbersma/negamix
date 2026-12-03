// SPDX-License-Identifier: BSL-1.0
// S8c: streaming exact acceptance of a boundary state's continuation.
//
// The pinned exact check (search::ContinuationSolver::candidate) materializes the boundary state's whole continuation:
// a forest of every row below it, the full continuation policy and per-row/per-history accumulators. The streaming
// check computes the same typed best-response values, masses and conditional saddle gap by a depth-first traversal of
// the PUBLIC tree below the boundary, and requests the continuation policy only for the information sets of the public
// state being expanded (a generator: a stored policy, a network, a recursive corrector), never for the whole subtree.
//
// What is held (and why depth-first alone does not make it path-sized):
//   * per public state on the current path: its live hidden histories (context, chance, both reaches) and, per action,
//     the children's returned values; histories, not rows, are the unit: a public state's information sets
//     aggregate ALL its histories with the same private channel, so the best response at an information set needs
//     every history of that public state at once (information-set aggregation), and LD6-like games have up to
//     |T0| x |T1| histories per public state;
//   * the generated policy rows of the public state being expanded, released when it returns (recomputed, not
//     cached: a public state is visited exactly once per check);
//   * typed outputs at the root (private-type storage: T0 + T1 values and masses).
// Peak memory is therefore sum over the deepest public path of (histories at that public state x per-history state),
// plus one public state's policy rows: bounded by the public depth times the widest public state, not by the subtree.
// Every container uses a counting allocator; peak and live bytes are measured, not estimated.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

#include <negamix/implicit_game.hpp>
#include <negamix/rules.hpp>
#include <negamix/search/forest.hpp>

namespace negamix::ext::search {

struct Meter {
    std::size_t live = 0, peak = 0;
    std::uint64_t allocations = 0;
};
inline thread_local Meter* meter = nullptr;

template <class T>
struct Counting {
    using value_type = T;
    Counting() = default;
    template <class U>
    Counting(const Counting<U>&) noexcept {}
    T* allocate(std::size_t n) {
        if (meter) {
            meter->live += n * sizeof(T);
            meter->peak = std::max(meter->peak, meter->live);
            ++meter->allocations;
        }
        return static_cast<T*>(::operator new(n * sizeof(T)));
    }
    void deallocate(T* p, std::size_t n) noexcept {
        if (meter) meter->live -= n * sizeof(T);
        ::operator delete(p);
    }
    template <class U>
    bool operator==(const Counting<U>&) const noexcept { return true; }
};
template <class T>
using Vec = std::vector<T, Counting<T>>;

// generator(rows, out): fill out[k * width + a] with (unnormalized, nonnegative) scores of global row rows[k]; rows are
// normalized as the pinned check normalizes its candidate (nonpositive totals give the uniform policy).
using Generator = std::function<void(std::span<const std::int32_t>, double*)>;
// A generator that also receives the public state (native observation) and both seats' own reaches per private
// channel at it (entry range x own policy along the path; zero for channels absent there): what a range-conditioned
// network needs to produce the policy of exactly that public state.
using RangedGenerator = std::function<void(std::int32_t, std::span<const double>, std::span<const double>,
                                           std::span<const std::int32_t>, double*)>;

struct StreamingResult {
    double gap = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> values[2], mass[2];  // typed best-response conditional values and counterfactual masses
    std::size_t peak_bytes = 0;              // measured peak of the traversal's containers
    std::uint64_t allocations = 0, histories = 0, public_states = 0, rows_generated = 0;
    std::size_t max_rows_live = 0, max_histories_per_state = 0;
};

template <GameRules R>
class StreamingCheck {
public:
    using Game = ImplicitGame<R>;
    using Ctx = typename Game::Ctx;

    StreamingCheck(const Game& game, const negamix::search::BoundaryState& state, std::span<const Ctx> contexts)
        : game_(&game), state_(&state), contexts_(contexts), units_(game.rules().units()),
          width_(static_cast<std::size_t>(game.width())) {}

    StreamingResult run(const double* x0, const double* x1, const Generator& generator) {
        Meter m;
        Meter* saved = meter;
        meter = &m;
        StreamingResult out;
        {
            generator_ = &generator;
            result_ = &out;
            const auto& b = *state_;
            Vec<Item> items;
            items.reserve(b.histories());
            for (std::size_t h = 0; h < b.histories(); ++h)
                items.push_back(Item{contexts_[h], b.chance[h], x0[b.history_type[0][h]], x1[b.history_type[1][h]]});
            Vec<double> br0(items.size()), br1(items.size());
            visit(items, br0, br1);
            double numerator = 0., denominator = 0.;
            for (int s = 0; s < 2; ++s) {
                out.values[s].assign(static_cast<std::size_t>(b.types[s]), 0.);
                out.mass[s].assign(static_cast<std::size_t>(b.types[s]), 0.);
            }
            for (std::size_t h = 0; h < b.histories(); ++h) {
                const auto t0 = static_cast<std::size_t>(b.history_type[0][h]);
                const auto t1 = static_cast<std::size_t>(b.history_type[1][h]);
                out.values[0][t0] += br0[h];
                out.values[1][t1] += br1[h];
                out.mass[0][t0] += b.chance[h] * x1[t1];
                out.mass[1][t1] += b.chance[h] * x0[t0];
                denominator += b.chance[h] * x0[t0] * x1[t1];
            }
            for (int s = 0; s < 2; ++s)
                for (std::size_t t = 0; t < out.values[s].size(); ++t) {
                    numerator += (s == 0 ? x0 : x1)[t] * out.values[s][t];
                    out.values[s][t] = out.mass[s][t] > 0. ? out.values[s][t] / out.mass[s][t] : 0.;
                }
            out.gap = denominator > 0. ? numerator / denominator : std::numeric_limits<double>::quiet_NaN();
        }
        out.peak_bytes = m.peak;
        out.allocations = m.allocations;
        meter = saved;
        return out;
    }

private:
    struct Item {
        Ctx ctx;
        double chance;  // absolute chance of the history
        double w0, w1;  // own reach of each seat, including its entry range
    };

    // Values per item, weighted: br0 = seat-0 utility under seat 0's best response x chance x w1; br1 likewise for
    // seat 1 (seat-1 utility) x chance x w0.
    void visit(Vec<Item>& items, Vec<double>& br0, Vec<double>& br1) {
        ++result_->public_states;
        result_->max_histories_per_state = std::max(result_->max_histories_per_state, items.size());
        const int actor = R::actor(items.front().ctx.state);
        for (const auto& it : items)
            if ((R::actor(it.ctx.state) >= 0) != (actor >= 0) || (actor >= 0 && R::actor(it.ctx.state) != actor))
                return mixed(items, br0, br1);
        if (actor == terminal_actor) {
            for (std::size_t k = 0; k < items.size(); ++k) {
                ++result_->histories;
                const double u = R::payoff(items[k].ctx.state) / units_;
                br0[k] = u * items[k].chance * items[k].w1;
                br1[k] = -u * items[k].chance * items[k].w0;
            }
            return;
        }
        if (actor == chance_actor) return mixed(items, br0, br1);
        decision(items, actor, br0, br1);
    }

    // A public state whose histories are not all at decisions of one seat (chance, or terminal and chance mixed):
    // expand every chance history (private or public) and every other history as itself, regroup by public node.
    void mixed(Vec<Item>& items, Vec<double>& br0, Vec<double>& br1) {
        std::map<std::pair<std::int32_t, int>, std::pair<Vec<Item>, Vec<std::size_t>>> groups;  // (pnode, kind)
        EdgeBuffer<R> edges;
        // a public state must not hold decisions and pending chance at once (its information sets would be split)
        std::map<std::int32_t, int> kinds;
        for (const auto& it : items) kinds[it.ctx.pnode] |= R::actor(it.ctx.state) == chance_actor ? 1 :
                                                             (R::actor(it.ctx.state) >= 0 ? 2 : 0);
        for (const auto& [pnode, k] : kinds)
            if (k == 3) throw std::logic_error("a public state holds decisions and pending chance together");
        for (std::size_t k = 0; k < items.size(); ++k) {
            const auto& it = items[k];
            const int a = R::actor(it.ctx.state);
            if (a != chance_actor) {
                auto& g = groups[{it.ctx.pnode, a == terminal_actor ? -1 : a}];
                g.first.push_back(it);
                g.second.push_back(k);
                continue;
            }
            ++result_->histories;
            game_->expand(it.ctx, edges);
            for (std::size_t e = 0; e < edges.size(); ++e) {
                const Ctx c = game_->child(it.ctx, static_cast<int>(e), edges[e], chance_actor, -1);
                const int ca = R::actor(c.state);
                auto& g = groups[{c.pnode, ca == terminal_actor ? -1 : (ca == chance_actor ? -2 : ca)}];
                g.first.push_back(Item{c, it.chance * edges[e].probability, it.w0, it.w1});
                g.second.push_back(k);
            }
        }
        std::fill(br0.begin(), br0.end(), 0.);
        std::fill(br1.begin(), br1.end(), 0.);
        for (auto& [key, g] : groups) {
            Vec<double> c0(g.first.size()), c1(g.first.size());
            visit(g.first, c0, c1);
            for (std::size_t j = 0; j < g.second.size(); ++j) {
                br0[g.second[j]] += c0[j];
                br1[g.second[j]] += c1[j];
            }
        }
    }

    void decision(Vec<Item>& items, int actor, Vec<double>& br0, Vec<double>& br1) {
        const std::size_t n = items.size();
        result_->histories += n;
        // information sets of the public state (all of its histories with the same private channel)
        Vec<std::int32_t> rows(n), unique;
        for (std::size_t k = 0; k < n; ++k) rows[k] = game_->info(items[k].ctx);
        unique.assign(rows.begin(), rows.end());
        std::sort(unique.begin(), unique.end());
        unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
        Vec<std::size_t> slot(n);
        for (std::size_t k = 0; k < n; ++k)
            slot[k] = static_cast<std::size_t>(std::lower_bound(unique.begin(), unique.end(), rows[k]) - unique.begin());
        // the policy of this public state only, generated on demand
        Vec<double> policy(unique.size() * width_, 0.);
        (*generator_)(std::span<const std::int32_t>(unique.data(), unique.size()), policy.data());
        result_->rows_generated += unique.size();
        result_->max_rows_live = std::max(result_->max_rows_live, unique.size());
        for (std::size_t r = 0; r < unique.size(); ++r) normalize(policy.data() + r * width_, game_->counts()[unique[r]]);
        EdgeBuffer<R> edges;
        game_->expand(items.front().ctx, edges);
        const std::size_t actions = edges.size();
        Vec<double> child0(n * actions), child1(n * actions);
        for (std::size_t a = 0; a < actions; ++a) {
            Vec<Item> next;
            next.reserve(n);
            for (std::size_t k = 0; k < n; ++k) {
                game_->expand(items[k].ctx, edges);
                if (edges.size() != actions) throw std::logic_error("action sets differ within a public state");
                const double p = policy[slot[k] * width_ + a];
                Item c{game_->child(items[k].ctx, static_cast<int>(a), edges[a], actor, rows[k]), items[k].chance,
                       items[k].w0, items[k].w1};
                (actor == 0 ? c.w0 : c.w1) *= p;
                next.push_back(c);
            }
            Vec<double> c0(n), c1(n);
            visit(next, c0, c1);
            for (std::size_t k = 0; k < n; ++k) {
                child0[k * actions + a] = c0[k];
                child1[k * actions + a] = c1[k];
            }
        }
        // the actor best-responds per information set (aggregated over its histories); the rival's values are the
        // children's sums (the actor's policy is already in the rival's weights)
        Vec<double>& own = actor == 0 ? child0 : child1;
        Vec<double>& rival = actor == 0 ? child1 : child0;
        Vec<double>& out_own = actor == 0 ? br0 : br1;
        Vec<double>& out_rival = actor == 0 ? br1 : br0;
        Vec<double> score(unique.size() * actions, 0.);
        for (std::size_t k = 0; k < n; ++k)
            for (std::size_t a = 0; a < actions; ++a) score[slot[k] * actions + a] += own[k * actions + a];
        Vec<std::size_t> best(unique.size(), 0);
        for (std::size_t r = 0; r < unique.size(); ++r)
            for (std::size_t a = 1; a < actions; ++a)
                if (score[r * actions + a] > score[r * actions + best[r]]) best[r] = a;
        for (std::size_t k = 0; k < n; ++k) {
            out_own[k] = own[k * actions + best[slot[k]]];
            double s = 0.;
            for (std::size_t a = 0; a < actions; ++a) s += rival[k * actions + a];
            out_rival[k] = s;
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
    std::size_t width_;
    const Generator* generator_ = nullptr;
    StreamingResult* result_ = nullptr;
};

}  // namespace negamix::ext::search
