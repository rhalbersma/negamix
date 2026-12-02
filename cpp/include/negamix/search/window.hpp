// SPDX-License-Identifier: BSL-1.0
// S7d prototype: depth-limited correction of one boundary state's continuation.
//
// The exact corrective solve of S3-S6 (`ContinuationSolver`) allocates the whole remaining subtree of a boundary
// state. `WindowSolver` instead solves only a window: the rows of that subtree above an inner horizon, with the
// inner boundary states valued by a range-conditioned provider (the frozen network's value head) at every
// iteration, exactly as the top-level search values its own boundary (the S1 contract, one batched call per seat
// update). PDCFR+ (alpha 2.3, beta 0, gamma 5, alternating) is unchanged. Below the window the continuation is
// supplied separately (network reconstruction at the window's inner ranges), and acceptance stays the exact typed
// best-response check of the composed continuation over the full subtree (`ContinuationSolver::candidate`).
//
// Interfaces kept minimal for later recursive selective correction: a forest rooted at the boundary state's
// histories with an inner horizon, entry ranges per root type, a provider of typed values per inner boundary state,
// the window's average policy and its inner boundary ranges.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "../numeric.hpp"
#include "../optimizer.hpp"
#include "backup.hpp"
#include "evaluators.hpp"
#include "forest.hpp"

namespace negamix::search {

// One inner boundary state of a window, valued by the provider (values: typed conditional, seat units).
struct WindowQuery {
    const BoundaryState* state;
    const double* range[2];
    const double* mass[2];
    double* values[2];
};
using WindowProvider = std::function<void(std::span<WindowQuery>)>;

template <GameRules R, bool M>
class WindowSolver {
public:
    WindowSolver(const Forest<R>& prefix, std::size_t b, Horizon inner)
        : state_(&prefix.boundary()[b]), forest_(prefix.game(), roots(prefix, b), std::move(inner)), backup_(forest_),
          table_(forest_.rows(), static_cast<std::size_t>(forest_.width())) {
        const std::size_t n = forest_.rows() * w();
        q_.resize(n);
        weighted_.resize(n);
        policy_.resize(n);
        own_.resize(forest_.rows());
        entry_.resize(2 * state_->histories());
        leaf_.resize(forest_.leaves());
        for (int s = 0; s < 2; ++s) root_range_[s].resize(static_cast<std::size_t>(state_->types[s]));
        const auto& inner_states = forest_.boundary();
        std::size_t types[2] = {0, 0};
        for (const auto& st : inner_states)
            for (int s = 0; s < 2; ++s) {
                offset_[s].push_back(types[s]);
                types[s] += static_cast<std::size_t>(st.types[s]);
            }
        for (int s = 0; s < 2; ++s) {
            range_[s].resize(types[s]);
            mass_[s].resize(types[s]);
            values_[s].resize(types[s]);
        }
        queries_.resize(inner_states.size());
        for (std::size_t k = 0; k < inner_states.size(); ++k) {
            queries_[k].state = &inner_states[k];
            for (int s = 0; s < 2; ++s) {
                queries_[k].range[s] = range_[s].data() + offset_[s][k];
                queries_[k].mass[s] = mass_[s].data() + offset_[s][k];
                queries_[k].values[s] = values_[s].data() + offset_[s][k];
            }
        }
    }

    // PDCFR+ on the window for `iterations` iterations from a fresh state at entry ranges x0, x1 (rescaled by
    // their maxima, as the continuation solver). The average policy is then in policy(), and the inner ranges under
    // it in ranges().
    void solve(const double* x0, const double* x1, int iterations, const WindowProvider& provider, Work& work) {
        const BoundaryState& b = *state_;
        const double* x[2] = {x0, x1};
        for (int s = 0; s < 2; ++s) {
            double top = 0.;
            for (std::int32_t t = 0; t < b.types[s]; ++t) top = std::max(top, x[s][t]);
            for (std::int32_t t = 0; t < b.types[s]; ++t)
                root_range_[s][static_cast<std::size_t>(t)] = top > 0. ? x[s][t] / top : 0.;
            for (std::size_t h = 0; h < b.histories(); ++h)
                entry_[2 * h + static_cast<std::size_t>(s)] = root_range_[s][static_cast<std::size_t>(b.history_type[s][h])];
        }
        const auto view = table_.view();
        const std::size_t n = forest_.rows() * w();
        std::fill(view.regret, view.regret + n, 0.);
        std::fill(view.average, view.average + n, 0.);
        std::fill(view.innovation, view.innovation + n, 0.);
        normalize_policy(view.regret, view.current, forest_.counts().data(), forest_.rows(), w());
        const std::uint64_t before = backup_.visits();
        for (int it = 1; it <= iterations; ++it) {
            for (int seat = 0; seat < 2; ++seat) {
                prepare(view.current);
                if (!queries_.empty()) {
                    provider(queries_);
                    ++calls_;
                    work.boundary_requests += queries_.size();
                }
                leaves(seat);
                backup_.seat_values(view.current, seat, leaf_.data(), entry_.data(), q_.data());
                own_reach(forest_.parents(), view.current, w(), own_.data());
                realization_weights(view.current, own_.data(), forest_.rows(), w(), weighted_.data());
                apply_seat(view, q_.data(), weighted_.data(), forest_.counts(), forest_.seats(), seat, schedule_, it, it);
                work.nested_rows_updated += rows(seat);
            }
        }
        normalize_policy(view.average, policy_.data(), forest_.counts().data(), forest_.rows(), w());
        prepare(policy_.data());
        ++work.nested_solves;
        work.nested_iterations += static_cast<std::uint64_t>(iterations);
        work.nested_histories += backup_.visits() - before;
    }

    const Forest<R>& forest() const noexcept { return forest_; }
    const std::vector<double>& policy() const noexcept { return policy_; }
    std::span<const WindowQuery> inner() const noexcept { return queries_; }
    std::uint64_t provider_calls() const noexcept { return calls_; }

    // Storage of the window solve (bytes): topology (forest + backup), strategic (4 PDCFR+ tables), scratch.
    std::size_t topology_bytes() const noexcept { return forest_.bytes() + backup_.topology_bytes(); }
    std::size_t strategic_bytes() const noexcept { return table_.bytes(); }
    std::size_t scratch_bytes() const noexcept {
        std::size_t b = (q_.capacity() + weighted_.capacity() + policy_.capacity() + own_.capacity() + entry_.capacity() +
                         leaf_.capacity()) * sizeof(double) + backup_.scratch_bytes();
        for (int s = 0; s < 2; ++s) b += (range_[s].capacity() + mass_[s].capacity() + values_[s].capacity()) * sizeof(double);
        return b;
    }

private:
    static std::vector<Root<R>> roots(const Forest<R>& prefix, std::size_t b) {
        const auto& state = prefix.boundary()[b];
        const auto& ctxs = prefix.boundary_contexts()[b];
        std::vector<Root<R>> out;
        for (std::size_t h = 0; h < ctxs.size(); ++h)
            out.push_back(Root<R>{ctxs[h], {state.history_type[0][h], state.history_type[1][h]}});
        return out;
    }
    std::size_t w() const noexcept { return static_cast<std::size_t>(forest_.width()); }
    std::uint64_t rows(int seat) const noexcept {
        std::uint64_t n = 0;
        for (const auto s : forest_.seats()) n += s == seat ? 1 : 0;
        return n;
    }

    // Inner ranges (root entry range times own reach inside the window) and masses under local policy p.
    void prepare(const double* p) {
        own_reach(forest_.parents(), p, w(), own_.data());
        const auto& inner = forest_.boundary();
        for (std::size_t k = 0; k < inner.size(); ++k) {
            const BoundaryState& st = inner[k];
            for (int s = 0; s < 2; ++s) {
                double* r = range_[s].data() + offset_[s][k];
                for (std::int32_t t = 0; t < st.types[s]; ++t) {
                    const auto u = static_cast<std::size_t>(t);
                    const Sequence q = st.sequence[s][u];
                    const double entry = root_range_[s][static_cast<std::size_t>(st.root_type[s][u])];
                    r[t] = q.info < 0 ? entry
                                      : entry * own_[static_cast<std::size_t>(q.info)] *
                                            p[static_cast<std::size_t>(q.info) * w() + static_cast<std::size_t>(q.action)];
                }
            }
            for (int s = 0; s < 2; ++s) {
                double* m = mass_[s].data() + offset_[s][k];
                const double* other = range_[1 - s].data() + offset_[1 - s][k];
                std::fill_n(m, st.types[s], 0.);
                for (std::size_t h = 0; h < st.histories(); ++h)
                    m[st.history_type[s][h]] += st.chance[h] * other[st.history_type[1 - s][h]];
            }
        }
    }

    void leaves(int seat) {
        const auto& inner = forest_.boundary();
        for (std::size_t k = 0; k < inner.size(); ++k) {
            const BoundaryState& st = inner[k];
            const double* v = values_[seat].data() + offset_[seat][k];
            const double* m = mass_[seat].data() + offset_[seat][k];
            for (std::size_t h = 0; h < st.histories(); ++h) {
                const auto t = static_cast<std::size_t>(st.history_type[seat][h]);
                leaf_[st.offset + h] = static_cast<double>(1 - 2 * seat) * (m[t] > 0. ? v[t] : 0.);
            }
        }
    }

    const BoundaryState* state_;
    Forest<R> forest_;
    Backup<R, M> backup_;
    StrategicTable table_;
    PredictiveDcfrPlus schedule_{2.3, 0., 5};
    std::vector<double> q_, weighted_, policy_, own_, entry_, leaf_, root_range_[2];
    std::vector<double> range_[2], mass_[2], values_[2];
    std::vector<std::size_t> offset_[2];
    std::vector<WindowQuery> queries_;
    std::uint64_t calls_ = 0;
};

}  // namespace negamix::search
