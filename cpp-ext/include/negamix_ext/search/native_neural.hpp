// SPDX-License-Identifier: BSL-1.0
// Native neural provider for the pinned search (extension 0.2.0): the S6 continuation reconstruction of
// training/neural_boundary.py (`FrozenNetwork.reconstruct`, called through `Provider`) in C++, on the native NNUE
// forward (negamix_ext/inference/nnue.hpp). It implements the core's `NeuralProvider` hook
// (negamix/search/evaluators.hpp at 78c19ed, unchanged), so a seat update never calls into Python.
//
// Semantics, identical to the Python reference:
//  * per query (one boundary state of a seat update), own reaches are propagated from the boundary ranges down the
//    state's public subtree with the network's own policy: child reach = parent reach (through the type-prefix map
//    when the chart has one), times, for the parent's actor, the policy probability of the public action taken;
//  * the network is read at every public state of the subtree with ranges = reach x type mask; one batch per relative
//    depth level over all queries (the Python batching; it changes only the forward counters, not the outputs);
//  * outputs: the continuation policy for the state's local rows (global rows `rows`, chart row (obs, rank)), zero
//    beyond each row's action count; typed values v_s[t] = scale * u_s(channel_s[t]) at the boundary state;
//  * nothing is cached between calls.
#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <negamix/search/evaluators.hpp>
#include <negamix_ext/inference/nnue.hpp>

namespace negamix::ext::search {

using NeuralQuery = negamix::search::NeuralQuery;

// The training chart the network was trained on (as exported by s0_export.py / read by FrozenNetwork).
struct Chart {
    std::size_t states = 0, types = 0, actions = 0;
    std::vector<std::int64_t> parent_obs, parent_action, seat, depth;  // per public state
    std::vector<std::uint8_t> type_mask;                                // [N, 2, T]
    std::vector<std::uint8_t> legal;                                    // [N, A]
    std::vector<double> chance;                                         // [N, T, T] (joint chance)
    std::vector<double> factor0, factor1;                               // [N, T] (independent chance), else empty
    std::vector<std::int64_t> prefix;                                   // [N, 2, T] type-prefix map, or empty
    std::vector<std::int64_t> row_obs, row_rank, counts;                // per global information-set row
    double scale = 1.;
    bool independent = false;

    void validate() const {
        const auto N = states, T = types, A = actions;
        auto need = [](bool ok, const char* what) {
            if (!ok) throw std::invalid_argument(std::string("native neural chart: ") + what);
        };
        need(parent_obs.size() == N && parent_action.size() == N && seat.size() == N && depth.size() == N, "per-state");
        need(type_mask.size() == N * 2 * T, "type_mask");
        need(legal.size() == N * A, "legal");
        need(independent ? (factor0.size() == N * T && factor1.size() == N * T) : chance.size() == N * T * T, "chance");
        need(prefix.empty() || prefix.size() == N * 2 * T, "prefix");
        need(row_obs.size() == row_rank.size() && row_obs.size() == counts.size(), "rows");
        need(T <= 256, "at most 256 types");
    }
};

// One boundary state as the search sees it: chart observation, chart channel of each native type, global rows of
// its continuation forest (local row order).
struct BoundaryLayout {
    std::int32_t observation = -1;
    std::vector<std::int32_t> channels[2];
    std::vector<std::int32_t> rows;
};

struct ProviderCounters {
    std::uint64_t calls = 0, queries = 0, forwards = 0, states_evaluated = 0, max_states = 0;
    std::uint64_t inference_ns = 0, total_ns = 0;
};

class NativeReconstructor {
public:
    NativeReconstructor(std::shared_ptr<const inference::Nnue> net, Chart chart)
        : net_(std::move(net)), chart_(std::move(chart)) {
        chart_.validate();
        levels_.resize(chart_.states);
        std::int64_t top = 0;
        for (auto d : chart_.depth) top = std::max(top, d);
        by_depth_.resize(static_cast<std::size_t>(top) + 1);
        for (std::size_t o = 0; o < chart_.states; ++o) by_depth_[static_cast<std::size_t>(chart_.depth[o])].push_back(o);
    }

    const Chart& chart() const noexcept { return chart_; }
    const inference::Nnue& network() const noexcept { return *net_; }
    const ProviderCounters& counters() const noexcept { return counters_; }
    void reset_counters() noexcept { counters_ = {}; }

    // Public states at or below o, by relative depth level (as FrozenNetwork.subtree; levels in chart order).
    const std::vector<std::vector<std::size_t>>& subtree(std::size_t o) {
        auto& out = levels_[o];
        if (!out.empty()) return out;
        std::vector<std::uint8_t> inside(chart_.states, 0);
        inside[o] = 1;
        out.push_back({o});
        for (std::size_t d = static_cast<std::size_t>(chart_.depth[o]) + 1; d < by_depth_.size(); ++d) {
            std::vector<std::size_t> level;
            for (auto x : by_depth_[d]) {
                const auto p = chart_.parent_obs[x];
                if (p >= 0 && inside[static_cast<std::size_t>(p)]) level.push_back(x);
            }
            if (level.empty()) break;
            for (auto x : level) inside[x] = 1;
            out.push_back(std::move(level));
        }
        return out;
    }

    // Reconstruct every query: layout[q.state] describes the boundary state; outputs are written through the query's
    // pointers (policy: rows x width, zero-filled; values per seat and type).
    void reconstruct(std::span<const BoundaryLayout> layout, std::span<NeuralQuery> queries, std::size_t width) {
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        const std::size_t T = chart_.types, A = chart_.actions;
        if (width != A) throw std::invalid_argument("native neural: chart width differs from the engine width");
        ++counters_.calls;
        counters_.queries += queries.size();
        // reach [2, T] and outputs per public state touched by this call
        std::map<std::size_t, std::vector<double>> reach, policy, values;
        std::vector<std::vector<std::size_t>> levels;
        for (const auto& q : queries) {
            const auto& b = layout[static_cast<std::size_t>(q.state)];
            const auto o = static_cast<std::size_t>(b.observation);
            std::vector<double> r(2 * T, 0.);
            for (int s = 0; s < 2; ++s)
                for (std::size_t t = 0; t < b.channels[s].size(); ++t)
                    r[static_cast<std::size_t>(s) * T + static_cast<std::size_t>(b.channels[s][t])] = q.range[s][t];
            reach[o] = std::move(r);
            const auto& sub = subtree(o);
            for (std::size_t d = 0; d < sub.size(); ++d) {
                if (levels.size() <= d) levels.emplace_back();
                levels[d].insert(levels[d].end(), sub[d].begin(), sub[d].end());
            }
        }
        std::vector<double> ranges, compat, c0, c1, v(2 * T), p(2 * T * A);
        for (const auto& level : levels) {
            for (const auto o : level) {
                if (reach.contains(o)) continue;
                const auto prev = static_cast<std::size_t>(chart_.parent_obs[o]);
                const auto action = static_cast<std::size_t>(chart_.parent_action[o]);
                const auto& rp = reach.at(prev);
                std::vector<double> r(2 * T);
                for (std::size_t s = 0; s < 2; ++s)
                    for (std::size_t t = 0; t < T; ++t)
                        r[s * T + t] = rp[s * T + (chart_.prefix.empty() ? t : static_cast<std::size_t>(prefix(o, s, t)))];
                const auto actor = seat_index(chart_.seat[prev]);
                const auto& pol = policy.at(prev);  // [T, A] of the parent's acting seat
                for (std::size_t t = 0; t < T; ++t) {
                    const auto pt = chart_.prefix.empty() ? t : static_cast<std::size_t>(prefix(o, actor, t));
                    r[actor * T + t] = r[actor * T + t] * pol[pt * A + action];
                }
                reach[o] = std::move(r);
            }
            const auto ti = clock::now();
            for (const auto o : level) {
                const auto& r = reach.at(o);
                std::vector<double> masked(2 * T);
                for (std::size_t k = 0; k < 2 * T; ++k) masked[k] = r[k] * (chart_.type_mask[o * 2 * T + k] ? 1. : 0.);
                net_->forward(o, masked.data(), chart_.independent ? nullptr : chart_.chance.data() + o * T * T,
                              chart_.independent ? chart_.factor0.data() + o * T : nullptr,
                              chart_.independent ? chart_.factor1.data() + o * T : nullptr,
                              chart_.type_mask.data() + o * 2 * T, chart_.legal.data() + o * A, v.data(), p.data());
                const auto s = seat_index(chart_.seat[o]);
                policy[o].assign(p.begin() + static_cast<std::ptrdiff_t>(s * T * A),
                                 p.begin() + static_cast<std::ptrdiff_t>((s + 1) * T * A));
                values[o] = v;
            }
            counters_.inference_ns += static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - ti).count());
            ++counters_.forwards;
            counters_.states_evaluated += level.size();
            counters_.max_states = std::max<std::uint64_t>(counters_.max_states, level.size());
        }
        for (auto& q : queries) {
            const auto& b = layout[static_cast<std::size_t>(q.state)];
            const auto o = static_cast<std::size_t>(b.observation);
            std::fill(q.policy, q.policy + b.rows.size() * A, 0.);
            for (std::size_t j = 0; j < b.rows.size(); ++j) {
                const auto i = static_cast<std::size_t>(b.rows[j]);
                const auto ro = static_cast<std::size_t>(chart_.row_obs[i]);
                const auto rk = static_cast<std::size_t>(chart_.row_rank[i]);
                const auto c = static_cast<std::size_t>(chart_.counts[i]);
                const auto& pol = policy.at(ro);
                for (std::size_t a = 0; a < c; ++a) q.policy[j * A + a] = pol[rk * A + a];
            }
            const auto& val = values.at(o);
            for (std::size_t s = 0; s < 2; ++s)
                for (std::size_t t = 0; t < b.channels[s].size(); ++t)
                    q.values[s][t] = chart_.scale * val[s * T + static_cast<std::size_t>(b.channels[s][t])];
        }
        counters_.total_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t0).count());
    }

private:
    // NumPy indexing of the seat axis (FrozenNetwork: pol[k, seat]): a negative seat wraps.
    static std::size_t seat_index(std::int64_t s) { return static_cast<std::size_t>(s < 0 ? s + 2 : s); }
    std::int64_t prefix(std::size_t o, std::size_t s, std::size_t t) const {
        return chart_.prefix[(o * 2 + s) * chart_.types + t];
    }

    std::shared_ptr<const inference::Nnue> net_;
    Chart chart_;
    std::vector<std::vector<std::vector<std::size_t>>> levels_;
    std::vector<std::vector<std::size_t>> by_depth_;
    ProviderCounters counters_;
};

}  // namespace negamix::ext::search
