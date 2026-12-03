// SPDX-License-Identifier: BSL-1.0
// Boundary contract and exact boundary evaluators for depth-limited recursive search.
//
// Contract (what any evaluator, including a future neural one, receives and returns)
// ---------------------------------------------------------------------------------
// The engine calls `evaluate(batch, out, work)` once per seat update with one request per public boundary
// state of the prefix (a batch). A request carries
//   * `state`: the public boundary state: observation id, acting seat, public decision depth, and its
//     compatible hidden histories h with absolute chance c(h) and private entry types (t_0(h), t_1(h)).
//     A type is a seat's private channel at that public state (its complete private observation history:
//     a card, or LD6's tuple of own rolls), indexed 0..T_i-1 in first-appearance order; `channel_of_type`
//     maps back. Compatibility is exactly the history list (card removal: absent pairs);
//   * `range[i][t]`: own realization reach x_i of type t's entry sequence under the current prefix policy,
//     unnormalized, possibly zero;
//   * `seat`: the seat whose traversal asked (both seats' values are returned).
// A typed (range-conditioned) evaluator returns, for both seats, conditional counterfactual values
//   v_i[t] = B_i[t] / M_i[t],  M_i[t] = sum_{h: t_i(h)=t} c(h) x_{1-i}[t_{1-i}(h)],
// in seat-i payoff units (rule payoff / units, positive = good for seat i). B_i[t] is the counterfactual
// value of entering with type t (for an equilibrium boundary: seat i's typed best response against the
// rival's continuation). v_i[t] must be invariant to positive rescaling of either range (evaluators may
// normalize). Where M_i[t] = 0 the value is ignored: the engine uses 0 (zero counterfactual mass, zero
// contribution, no replacement belief). Where x_i[t] = 0 but M_i[t] > 0 the value is used (off-support
// deviations); this is where equilibrium selection matters (see docs/native-search.md, zero range).
// The engine turns typed values into leaf values in player-0 units: leaf(h) = (1 - 2i) v_i[t_i(h)] for
// seat i's traversal, so parents accumulate q[I, a] += (1 - 2i) c x_{1-i} leaf = B_i once per type.
// A history-resolved evaluator (exact fixed profile) instead returns one player-0 value per hidden history,
// u(h), used for both seats. Calls, requests, histories and batch sizes are counted in `Work`.
#pragma once

#include <algorithm>
#include <functional>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../numeric.hpp"
#include "../optimizer.hpp"
#include "backup.hpp"

namespace negamix::search {

struct BoundaryRequest {
    const BoundaryState* state;
    const double* range[2];  // [T_i]
    const double* mass[2];   // [T_i], M_i computed by the engine from chance and the rival range
    int seat;
};

struct BoundaryResponse {
    double* values[2];  // [T_i] conditional values (typed evaluators)
    double* history;    // [H] player-0 values (history-resolved evaluators)
};

struct Work {
    std::uint64_t histories = 0;              // prefix backup history visits (incl. boundary leaves)
    std::uint64_t setup_histories = 0;        // forest discovery and materialization
    std::uint64_t rows_updated = 0;           // prefix strategic row updates
    std::uint64_t seat_updates = 0;
    std::uint64_t boundary_calls = 0;         // evaluator batch calls
    std::uint64_t boundary_requests = 0;      // public boundary states in those batches
    std::uint64_t boundary_histories = 0;     // hidden histories in those requests
    std::uint64_t boundary_max_batch = 0;
    std::uint64_t cache_hits = 0;
    std::uint64_t continuation_histories = 0; // fixed-profile continuation evaluation
    std::uint64_t nested_solves = 0;
    std::uint64_t nested_iterations = 0;
    std::uint64_t nested_histories = 0;       // nested backups and typed best responses
    std::uint64_t nested_rows_updated = 0;
    std::uint64_t nested_unreached = 0;       // solves at a public state of zero joint mass
    std::uint64_t provisional_evaluations = 0;  // previous continuation re-evaluated at new ranges (one BR pass)
    std::uint64_t provisional_accepted = 0;     // ... and used because its conditional gap was <= tolerance
    std::uint64_t provisional_histories = 0;    // history visits of all provisional evaluations
    std::uint64_t provisional_wasted = 0;       // ... of the rejected ones (followed by a corrective re-solve)
    std::uint64_t adaptive_checks = 0;          // S4 acceptance checks inside fresh solves (gap evaluations)
    std::uint64_t early_accepted = 0;           // S4 fresh solves accepted before the iteration maximum
    std::uint64_t tremble_checks = 0;           // S4 typed (trembled-range) checks
    std::uint64_t tremble_rejections = 0;       // ... that rejected a ranged-acceptable evaluation
    std::uint64_t max_satisfied = 0;            // S5-0 fresh solves that ran to the maximum and whose final gap <= tau
    std::uint64_t max_exhausted = 0;            // S5-0 ... whose final gap > tau (budget exhausted, used anyway)
    std::uint64_t max_untested = 0;             // S5-0 ... without a tolerance test (always-solve, S3c reuse fresh solves)
    double exhausted_gap_max = 0.;              // S5-0 largest residual conditional gap of an exhausted evaluation
    double accepted_error = 0.;                 // S4 sum of gap x joint mass over accepted (reused or early) evaluations
    double residual_error = 0.;                 // S4 sum of gap x joint mass over evaluations run to the maximum
    double nested_gap_max = 0.;               // max conditional saddle gap of reached solves
    double nested_gap_sum = 0.;
    double nested_gap_last = 0.;
    std::uint64_t neural_calls = 0;             // S6 network provider calls (one per seat update batch)
    std::uint64_t neural_queries = 0;           // boundary states reconstructed in those calls
    std::uint64_t neural_batch_max = 0;
    std::uint64_t neural_candidates = 0;        // reconstructed continuations checked exactly (one BR pass each)
    std::uint64_t neural_accepted = 0;          // ... and used (gap <= tau, and value discrepancy <= tau in value mode)
    std::uint64_t neural_value_rejections = 0;  // value mode: gap passed, value-head discrepancy failed
    std::uint64_t neural_values_used = 0;       // value mode: boundary values taken from the value head

    void absorb(const Work& o) {
        histories += o.histories;
        setup_histories += o.setup_histories;
        rows_updated += o.rows_updated;
        seat_updates += o.seat_updates;
        boundary_calls += o.boundary_calls;
        boundary_requests += o.boundary_requests;
        boundary_histories += o.boundary_histories;
        boundary_max_batch = std::max(boundary_max_batch, o.boundary_max_batch);
        cache_hits += o.cache_hits;
        continuation_histories += o.continuation_histories;
        nested_solves += o.nested_solves;
        nested_iterations += o.nested_iterations;
        nested_histories += o.nested_histories;
        nested_rows_updated += o.nested_rows_updated;
        nested_unreached += o.nested_unreached;
        provisional_evaluations += o.provisional_evaluations;
        provisional_accepted += o.provisional_accepted;
        provisional_histories += o.provisional_histories;
        provisional_wasted += o.provisional_wasted;
        adaptive_checks += o.adaptive_checks;
        early_accepted += o.early_accepted;
        tremble_checks += o.tremble_checks;
        tremble_rejections += o.tremble_rejections;
        max_satisfied += o.max_satisfied;
        max_exhausted += o.max_exhausted;
        max_untested += o.max_untested;
        exhausted_gap_max = std::max(exhausted_gap_max, o.exhausted_gap_max);
        accepted_error += o.accepted_error;
        residual_error += o.residual_error;
        nested_gap_max = std::max(nested_gap_max, o.nested_gap_max);
        nested_gap_sum += o.nested_gap_sum;
        nested_gap_last = o.nested_gap_last;
        neural_calls += o.neural_calls;
        neural_queries += o.neural_queries;
        neural_batch_max = std::max(neural_batch_max, o.neural_batch_max);
        neural_candidates += o.neural_candidates;
        neural_accepted += o.neural_accepted;
        neural_value_rejections += o.neural_value_rejections;
        neural_values_used += o.neural_values_used;
    }
};

// Work counters as a flat vector (checkpoints).
inline std::vector<double> save_work(const Work& w) {
    return {static_cast<double>(w.histories), static_cast<double>(w.setup_histories), static_cast<double>(w.rows_updated),
            static_cast<double>(w.seat_updates), static_cast<double>(w.boundary_calls), static_cast<double>(w.boundary_requests),
            static_cast<double>(w.boundary_histories), static_cast<double>(w.boundary_max_batch), static_cast<double>(w.cache_hits),
            static_cast<double>(w.continuation_histories), static_cast<double>(w.nested_solves),
            static_cast<double>(w.nested_iterations), static_cast<double>(w.nested_histories),
            static_cast<double>(w.nested_rows_updated), static_cast<double>(w.nested_unreached), w.nested_gap_max,
            w.nested_gap_sum, w.nested_gap_last, static_cast<double>(w.provisional_evaluations),
            static_cast<double>(w.provisional_accepted), static_cast<double>(w.provisional_histories),
            static_cast<double>(w.provisional_wasted), static_cast<double>(w.adaptive_checks),
            static_cast<double>(w.early_accepted), static_cast<double>(w.tremble_checks),
            static_cast<double>(w.tremble_rejections), w.accepted_error, w.residual_error,
            static_cast<double>(w.max_satisfied), static_cast<double>(w.max_exhausted), static_cast<double>(w.max_untested),
            w.exhausted_gap_max, static_cast<double>(w.neural_calls), static_cast<double>(w.neural_queries),
            static_cast<double>(w.neural_batch_max), static_cast<double>(w.neural_candidates),
            static_cast<double>(w.neural_accepted), static_cast<double>(w.neural_value_rejections),
            static_cast<double>(w.neural_values_used)};
}
inline Work load_work(const double* v) {
    Work w;
    auto u = [](double x) { return static_cast<std::uint64_t>(x); };
    w.histories = u(v[0]); w.setup_histories = u(v[1]); w.rows_updated = u(v[2]); w.seat_updates = u(v[3]);
    w.boundary_calls = u(v[4]); w.boundary_requests = u(v[5]); w.boundary_histories = u(v[6]);
    w.boundary_max_batch = u(v[7]); w.cache_hits = u(v[8]); w.continuation_histories = u(v[9]);
    w.nested_solves = u(v[10]); w.nested_iterations = u(v[11]); w.nested_histories = u(v[12]);
    w.nested_rows_updated = u(v[13]); w.nested_unreached = u(v[14]); w.nested_gap_max = v[15];
    w.nested_gap_sum = v[16]; w.nested_gap_last = v[17];
    w.provisional_evaluations = u(v[18]); w.provisional_accepted = u(v[19]); w.provisional_histories = u(v[20]);
    w.provisional_wasted = u(v[21]);
    w.adaptive_checks = u(v[22]); w.early_accepted = u(v[23]); w.tremble_checks = u(v[24]);
    w.tremble_rejections = u(v[25]); w.accepted_error = v[26]; w.residual_error = v[27];
    w.max_satisfied = u(v[28]); w.max_exhausted = u(v[29]); w.max_untested = u(v[30]); w.exhausted_gap_max = v[31];
    w.neural_calls = u(v[32]); w.neural_queries = u(v[33]); w.neural_batch_max = u(v[34]); w.neural_candidates = u(v[35]);
    w.neural_accepted = u(v[36]); w.neural_value_rejections = u(v[37]); w.neural_values_used = u(v[38]);
    return w;
}
inline constexpr std::size_t work_size = 39;

struct SearchConfig {
    int nested_iterations = 256;   // nested PDCFR+ iterations per solve (maximum with a tolerance)
    double nested_tolerance = 0.;  // stop when the conditional saddle gap <= tolerance (0: fixed budget)
    int nested_check = 0;          // gap check period for the tolerance (0: every 16 iterations)
    bool nested_cache = true;      // reuse a solve when both ranges are bitwise unchanged (as #67)
    // Provisional evaluation before commit (S3c): when > 0, a boundary state is first evaluated by re-evaluating the
    // previous continuation solution at the new ranges (typed best responses, one pass); its exact conditional saddle
    // gap is the criterion: <= tolerance accepts it, otherwise a corrective fresh solve replaces it. The seat update
    // then commits with whichever evaluation was used (exact for the committed trajectory given that evaluation).
    double provisional_tolerance = 0.;

    // S4 adaptive continuation budgets (active when budget_rule >= 0). Per boundary state and update a rule picks
    // whether to try reusing the previous continuation and the initial budget n0 of a fresh solve; the fresh solve then
    // continues in chunks of budget_check iterations while the acceptance test fails, up to nested_iterations. The
    // acceptance test is exact: ranged conditional saddle gap <= tau_t = accept_tolerance * t^-tolerance_power (t the
    // outer round), optionally the trembled-range gap <= tremble_tolerance, and, with an error budget, tau_t = 0 once
    // the accepted error (sum of gap x joint mass) reaches error_budget. tau_t <= 0 never accepts. The update commits
    // only after this (corrective re-search precedes the commit).
    int budget_rule = -1;          // -1 off; 0 fixed; 1 previous gap; 2 range change; 3 surprise; 4 suspense; 5 fragility
    int budget_low = 16;           // initial budget when the signal is calm
    int budget_high = 256;         // initial budget otherwise
    int budget_check = 16;         // continuation chunk
    bool try_reuse = true;         // rule 0: attempt reuse of the previous continuation
    double signal_threshold = 0.;  // rules 2-5: calm iff signal <= threshold
    double accept_tolerance = 0.;
    double tolerance_power = 0.;
    double error_budget = 0.;      // 0: none
    double tremble = 0.;           // typed criterion: floor e > 0 for positive ranges (e < 0: uniform tremble; 0: off)
    double tremble_tolerance = 0.;

    // S5a historical replay. replay_log: record every fresh solve (state, raw ranges, iterations) and every
    // accumulation event (round, seat, state, index of the solve whose continuation was used, the seat's range), so the
    // complete-strategy continuation average can be recomputed at deployment. oracle: keep the materialized
    // continuation average (false: replay only).
    bool replay_log = false;
    bool oracle = true;
    bool commitments = false;      // S5b: running bound on the opponent's typed counterfactual values (Theta(types))

    // S6 neural continuation reconstruction (needs a provider, `NestedEquilibrium::set_neural`; adaptive rules only).
    // neural: before any solve, the provider reconstructs every requested state's continuation policy (and typed
    // values) at the current ranges; the reconstructed continuation is checked exactly (ranged conditional saddle gap
    // <= tau, one typed best-response pass) and used if it passes. neural_init: a corrective solve starts from the
    // reconstructed policy as its initial current policy, with the zero regrets, zero average, zero innovation and
    // iteration clock of a fresh solve. neural_values: on acceptance the boundary values are the value head's, which
    // additionally must lie within tau of the candidate's exact typed best-response values (ranged, as the gap).
    // forget: every continuation solver drops its solution after the update commits (no persistent continuation;
    // implies no range cache), so nothing but the network can carry a continuation across updates.
    bool neural = false;
    bool neural_init = false;
    bool neural_values = false;
    bool forget = false;
    // S7e optimizer-compatible warm start (with neural_init): regrets proportional to the reconstructed policy at this
    // scale (0: zero regrets, the S6 policy-only warm start) and the iteration clock offset of the corrective solve.
    double neural_regret_scale = 0.;
    int neural_clock = 0;
};

// Initial state of a fresh nested solve (S6/S7e): PDCFR+ itself is unchanged.
struct WarmStart {
    const double* policy = nullptr;  // initial current policy, local rows x width (null: uniform)
    double regret_scale = 0.;        // > 0: regrets = scale * G(I) * policy (G: L1 instantaneous regret under policy)
    std::int64_t clock = 0;          // iteration clock offset: the first iteration runs at t = clock + 1
};

// S6: one reconstruction query of the neural provider (one boundary state of a seat update batch).
struct NeuralQuery {
    std::int32_t state;              // boundary state index
    const double* range[2];          // raw ranges per type (as in the BoundaryRequest)
    double* policy;                  // out: continuation policy, local forest rows x width
    double* values[2];               // out: typed conditional values per seat (value head)
};
using NeuralProvider = std::function<void(std::span<NeuralQuery>)>;

// A boundary evaluator: one batched call per seat update.
template <class E>
concept RangeEvaluator = requires(E& e, std::span<const BoundaryRequest> batch, std::span<BoundaryResponse> out,
                                  Work& work) {
    { E::history_resolved } -> std::convertible_to<bool>;
    e.evaluate(batch, out, work);
    { e.bytes() } -> std::convertible_to<std::size_t>;
};

// An evaluator that also supplies a deployable continuation policy (written into the global profile).
template <class E>
concept DeployingEvaluator = RangeEvaluator<E> && requires(E& e, std::span<const BoundaryRequest> batch,
                                                           double* global, Work& work) {
    e.deploy(batch, global, work);
};

inline void record_batch(std::span<const BoundaryRequest> batch, Work& work) {
    ++work.boundary_calls;
    work.boundary_requests += batch.size();
    work.boundary_max_batch = std::max<std::uint64_t>(work.boundary_max_batch, batch.size());
    for (const auto& r : batch) work.boundary_histories += r.state->histories();
}

// ------------------------------------------------------------------------------------------------
// (1) Full depth: no boundary state ever exists.
struct NoBoundary {
    static constexpr bool history_resolved = true;
    template <class Forest>
    NoBoundary(const Forest& forest, const double*, const SearchConfig&) {
        if (!forest.boundary().empty()) throw std::logic_error("full-depth evaluator with a cut horizon");
    }
    void evaluate(std::span<const BoundaryRequest>, std::span<BoundaryResponse>, Work&) {}
    std::size_t bytes() const noexcept { return 0; }
    Work setup() const noexcept { return {}; }
};

// ------------------------------------------------------------------------------------------------
// (2) Exact fixed profile: u(h) = conditional history payoff under the fixed blueprint continuation of both
// seats, evaluated once by recursion over the continuation forest. Together with the prefix this is a fixed
// finite game. With `Typed`, the same values are passed through the typed (range-conditioned) contract,
// v_i[t] = sum_h c x_{1-i} (1-2i) u(h) / M_i[t]: a control for the typed path and the neural contract.
template <GameRules R, bool M, bool Typed = false>
class FixedProfile {
public:
    static constexpr bool history_resolved = !Typed;

    FixedProfile(const Forest<R>& prefix, const double* blueprint, const SearchConfig&) {
        u_.assign(prefix.leaves(), 0.);
        if (prefix.boundary().empty()) return;
        std::vector<Root<R>> roots;
        for (std::size_t b = 0; b < prefix.boundary().size(); ++b) {
            const auto& state = prefix.boundary()[b];
            const auto& ctxs = prefix.boundary_contexts()[b];
            for (std::size_t h = 0; h < ctxs.size(); ++h)
                roots.push_back(Root<R>{ctxs[h], {state.history_type[0][h], state.history_type[1][h]}});
        }
        forest_.emplace(prefix.game(), std::move(roots), Horizon{});
        const auto w = static_cast<std::size_t>(prefix.width());
        std::vector<double> local(forest_->rows() * w);
        for (std::size_t i = 0; i < forest_->rows(); ++i)
            std::copy_n(blueprint + static_cast<std::size_t>(forest_->global_of()[i]) * w, w, local.data() + i * w);
        Backup<R, M> backup(*forest_);
        backup.root_values(local.data(), nullptr, u_.data());
        setup_.setup_histories = forest_->setup_visits();
        setup_.continuation_histories = backup.visits();
        // Setup-peak bytes: continuation forest and, when materialized, its arrays (transient traversal
        // scratch excluded). Only u(h) persists; the continuation forest is released after setup.
        bytes_ = forest_->bytes() + backup.topology_bytes() + u_.size() * sizeof(double);
        forest_.reset();
    }

    void evaluate(std::span<const BoundaryRequest> batch, std::span<BoundaryResponse> out, Work& work) {
        record_batch(batch, work);
        for (std::size_t k = 0; k < batch.size(); ++k) {
            const BoundaryState& b = *batch[k].state;
            const double* u = u_.data() + b.offset;
            if constexpr (!Typed) {
                std::copy_n(u, b.histories(), out[k].history);
            } else {
                for (int s = 0; s < 2; ++s) {
                    double* v = out[k].values[s];
                    std::fill_n(v, b.types[s], 0.);
                    for (std::size_t h = 0; h < b.histories(); ++h) {
                        const auto t = static_cast<std::size_t>(b.history_type[s][h]);
                        const double other = batch[k].range[1 - s][b.history_type[1 - s][h]];
                        v[t] += b.chance[h] * other * (static_cast<double>(1 - 2 * s) * u[h]);
                    }
                    for (std::int32_t t = 0; t < b.types[s]; ++t)
                        v[t] = batch[k].mass[s][t] > 0. ? v[t] / batch[k].mass[s][t] : 0.;
                }
            }
        }
    }

    const std::vector<double>& values() const noexcept { return u_; }
    std::size_t bytes() const noexcept { return bytes_; }
    Work setup() const noexcept { return setup_; }

private:
    std::optional<Forest<R>> forest_;
    std::vector<double> u_;
    Work setup_;
    std::size_t bytes_ = 0;
};

// ------------------------------------------------------------------------------------------------
// Native nested PDCFR+ solve of one public boundary state's continuation given both boundary ranges.
//
// The continuation forest has the boundary state's hidden histories as roots. Seat i's counterfactual
// values use chance c(h) and the rival's entry reach x_{1-i}(h) times its continuation reach; own entry
// reach never enters seat i's values, and realization (averaging) weights use continuation-only own reach,
// so a zero-range type still learns a response against the rival's iterates and has a deployable average.
// Ranges are rescaled by their maxima (values and policies are invariant). The optimizer is the #73
// alternating PDCFR+ (alpha 2.3, beta 0, gamma 5) from the uniform policy with zero regrets, independently
// for each solve. Output: the average continuation policy sigma, both seats' typed best responses B_i[t]
// against sigma_{1-i}, masses M_i[t], values B/M, and the conditional saddle gap
//   gap = (sum_t x_0[t] B_0[t] + sum_t x_1[t] B_1[t]) / sum_h c x_0 x_1,
// which bounds the ranged subgame's exploitability per unit of public-state probability. It says nothing
// about zero-range types: their values depend on which equilibrium the solver selects.
template <GameRules R, bool M>
class ContinuationSolver {
public:
    ContinuationSolver(const ContinuationSolver&) = delete;
    ContinuationSolver& operator=(const ContinuationSolver&) = delete;
    ContinuationSolver(const Forest<R>& prefix, std::size_t b)
        : state_(&prefix.boundary()[b]), forest_(prefix.game(), roots(prefix, b), Horizon{}), backup_(forest_),
          table_(forest_.rows(), static_cast<std::size_t>(forest_.width())) {
        const std::size_t n = forest_.rows() * w();
        q_.resize(n);
        weighted_.resize(n);
        policy_.resize(n);
        own_.resize(forest_.rows());
        entry_.resize(2 * state_->histories());
        for (int s = 0; s < 2; ++s) {
            best_[s].resize(static_cast<std::size_t>(state_->types[s]));
            mass_[s].resize(static_cast<std::size_t>(state_->types[s]));
            values_[s].resize(static_cast<std::size_t>(state_->types[s]));
            range_[s].resize(static_cast<std::size_t>(state_->types[s]));
        }
        for (const auto s : forest_.seats()) rows_[static_cast<std::size_t>(s)] += 1;
    }

    // Solve at ranges x_0, x_1 (per type of this boundary state). Returns the conditional gap (NaN if the
    // public state has zero joint mass).
    // Ranges are rescaled per seat by their maximum. A positive maximum, however small (subnormal included), is a
    // reached seat with well-defined, scale-invariant values; only an all-zero range is the unreached convention.
    // Under DAZ (denormals-are-zero) a subnormal range reads as zero and therefore follows the zero-range convention.
    void set_ranges(const double* x0, const double* x1) {
        const BoundaryState& b = *state_;
        const double* x[2] = {x0, x1};
        for (int s = 0; s < 2; ++s) {
            double top = 0.;
            for (std::int32_t t = 0; t < b.types[s]; ++t) top = std::max(top, x[s][t]);
            const double scale = top > 0. ? 1. / top : 0.;
            if (std::isfinite(scale)) {  // engine 0.1.0 path, bitwise unchanged whenever 1 / top is finite
                for (std::int32_t t = 0; t < b.types[s]; ++t) range_[s][static_cast<std::size_t>(t)] = x[s][t] * scale;
                for (std::size_t h = 0; h < b.histories(); ++h)
                    entry_[2 * h + static_cast<std::size_t>(s)] = x[s][b.history_type[s][h]] * scale;
            } else {  // 0.1.1: top < 1 / DBL_MAX (subnormal), 1 / top overflows; x / top is exact and in [0, 1]
                for (std::int32_t t = 0; t < b.types[s]; ++t) range_[s][static_cast<std::size_t>(t)] = x[s][t] / top;
                for (std::size_t h = 0; h < b.histories(); ++h)
                    entry_[2 * h + static_cast<std::size_t>(s)] = x[s][b.history_type[s][h]] / top;
            }
        }
    }

    bool has_solution() const noexcept { return iterations_ > 0; }
    bool accepted_early() const noexcept { return accepted_early_; }
    std::uint64_t take_checks() noexcept { return std::exchange(checks_, 0); }
    double value() const noexcept { return value_; }      // seat-0 best-response value per unit joint mass
    double suspense() const noexcept { return suspense_; }  // max spread of typed values over types with mass

    // Typed criterion: the ranged gap of the current policy at floored ranges, leaving every stored output unchanged.
    // Ranges are rescaled to a maximum of 1; with e > 0 every type with positive range is lifted to at least e (zero-range
    // types stay at zero: their limit has no direction, S1); with e < 0 every type is trembled to (1 - |e|) x + |e|
    // (uniform tremble, kept as the failed variant: symmetric absent types cancel, see docs S4b).
    double trembled_gap(double e, Work& work) {
        const BoundaryState& b = *state_;
        auto saved_entry = entry_;
        std::vector<double> saved_range[2] = {range_[0], range_[1]};
        std::vector<double> saved_best[2] = {best_[0], best_[1]};
        std::vector<double> saved_mass[2] = {mass_[0], mass_[1]};
        std::vector<double> saved_values[2] = {values_[0], values_[1]};
        const double saved_gap = gap_, saved_value = value_, saved_suspense = suspense_;
        for (int s = 0; s < 2; ++s) {
            for (auto& x : range_[s]) x = e > 0. ? (x > 0. ? std::max(x, e) : 0.) : (1. + e) * x - e;
            for (std::size_t h = 0; h < b.histories(); ++h)
                entry_[2 * h + static_cast<std::size_t>(s)] = range_[s][static_cast<std::size_t>(b.history_type[s][h])];
        }
        const std::uint64_t before = backup_.visits();
        evaluate_policy();
        work.nested_histories += backup_.visits() - before;
        ++work.tremble_checks;
        const double g = gap_;
        entry_ = std::move(saved_entry);
        for (int s = 0; s < 2; ++s) {
            range_[s] = std::move(saved_range[s]);
            best_[s] = std::move(saved_best[s]);
            mass_[s] = std::move(saved_mass[s]);
            values_[s] = std::move(saved_values[s]);
        }
        gap_ = saved_gap;
        value_ = saved_value;
        suspense_ = saved_suspense;
        return g;
    }

    // Provisional evaluation: the previous continuation policy, typed best responses and gap at new ranges.
    double provisional(const double* x0, const double* x1, Work& work) {
        set_ranges(x0, x1);
        const std::uint64_t before = backup_.visits();
        evaluate_policy();
        const std::uint64_t used = backup_.visits() - before;
        ++work.provisional_evaluations;
        work.provisional_histories += used;
        last_provisional_ = used;
        return gap_;
    }
    std::uint64_t last_provisional() const noexcept { return last_provisional_; }

    // S6: a supplied continuation (local rows x width) checked exactly at new ranges, as `provisional`.
    double candidate(const double* p, const double* x0, const double* x1, Work& work) {
        normalize_policy(p, policy_.data(), forest_.counts().data(), forest_.rows(), w());
        return provisional(x0, x1, work);
    }

    // S7: typed on-policy conditional values of policy_ (both seats follow it below the root), seat-s units, at the
    // ranges of the last evaluation (mass_ and entry_); zero where the counterfactual mass is zero.
    void onpolicy_values(double* out0, double* out1) {
        const BoundaryState& b = *state_;
        std::vector<double> rv(b.histories());
        backup_.root_values(policy_.data(), nullptr, rv.data());
        double* out[2] = {out0, out1};
        for (int s = 0; s < 2; ++s) {
            std::fill_n(out[s], b.types[s], 0.);
            for (std::size_t h = 0; h < b.histories(); ++h)
                out[s][b.history_type[s][h]] += b.chance[h] * entry_[2 * h + static_cast<std::size_t>(1 - s)] *
                                                 static_cast<double>(1 - 2 * s) * rv[h];
            for (std::int32_t t = 0; t < b.types[s]; ++t) {
                const double m = mass_[s][static_cast<std::size_t>(t)];
                out[s][t] = m > 0. ? out[s][t] / m : 0.;
            }
        }
    }

    // S6: drop the solution (no persistent continuation). The policy becomes uniform; nothing can be reused.
    void forget() {
        std::vector<double> zero(policy_.size(), 0.);
        normalize_policy(zero.data(), policy_.data(), forest_.counts().data(), forest_.rows(), w());
        iterations_ = 0;
        gap_ = std::numeric_limits<double>::quiet_NaN();
        value_ = std::numeric_limits<double>::quiet_NaN();
    }

    double solve(const double* x0, const double* x1, const SearchConfig& cfg, Work& work) {
        const int check = cfg.nested_check > 0 ? cfg.nested_check : 16;
        const double tol = cfg.nested_tolerance;
        // S3 reference behaviour: the final evaluation is repeated after an early stop (identical values, counted work).
        return solve_adaptive(x0, x1, cfg.nested_iterations, tol > 0. ? check : std::numeric_limits<int>::max(), check,
                              [&] { return tol > 0. && gap_ <= tol; }, work, true);
    }

    // Fresh solve from uniform with acceptance checks at iterations first, first + check, ... (< max_iterations); stops
    // at the first accepted check. Continuing a solve is identical to solving with more iterations from the start.
    template <class Accept>
    double solve_adaptive(const double* x0, const double* x1, int max_iterations, int first, int check, Accept&& accept,
                          Work& work, bool refinish = false, const WarmStart* warm = nullptr) {
        set_ranges(x0, x1);
        const auto view = table_.view();
        const std::size_t n = forest_.rows() * w();
        std::fill(view.regret, view.regret + n, 0.);
        std::fill(view.average, view.average + n, 0.);
        std::fill(view.innovation, view.innovation + n, 0.);
        std::fill(view.current, view.current + n, 0.);
        normalize_policy(view.regret, view.current, forest_.counts().data(), forest_.rows(), w());
        const std::uint64_t before = backup_.visits();
        // S6 warm start: only the initial current policy differs from a fresh solve (uniform rows reproduce it bitwise)
        if (warm && warm->policy) normalize_policy(warm->policy, view.current, forest_.counts().data(), forest_.rows(), w());
        // S7e compatible regrets: r(I, a) = scale * G(I) * p(I, a), G(I) the L1 instantaneous regret of row I under the
        // initial policy (one extra pass per seat), so the unchanged PDCFR+ map keeps the policy while the gains are small
        // relative to the regrets; the clock offset makes the first discount nonzero (t = clock + 1).
        if (warm && warm->regret_scale > 0.) {
            for (int seat = 0; seat < 2; ++seat) {
                backup_.seat_values(view.current, seat, nullptr, entry_.data(), q_.data());
                for (std::size_t i = 0; i < forest_.rows(); ++i) {
                    if (forest_.seats()[i] != seat) continue;
                    const auto c = static_cast<std::size_t>(forest_.counts()[i]);
                    const double* p = view.current + i * w();
                    const double* q = q_.data() + i * w();
                    double base = 0., g = 0.;
                    for (std::size_t a = 0; a < c; ++a) base += p[a] * q[a];
                    for (std::size_t a = 0; a < c; ++a) g += std::abs(q[a] - base);
                    for (std::size_t a = 0; a < c; ++a) view.regret[i * w() + a] = warm->regret_scale * g * p[a];
                }
            }
        }
        const std::int64_t t0 = warm ? warm->clock : 0;
        int it = 0;
        gap_ = std::numeric_limits<double>::quiet_NaN();
        accepted_early_ = false;
        while (it < max_iterations) {
            ++it;
            for (int seat = 0; seat < 2; ++seat) {
                backup_.seat_values(view.current, seat, nullptr, entry_.data(), q_.data());
                own_reach(forest_.parents(), view.current, w(), own_.data());
                realization_weights(view.current, own_.data(), forest_.rows(), w(), weighted_.data());
                apply_seat(view, q_.data(), weighted_.data(), forest_.counts(), forest_.seats(), seat, schedule_, t0 + it,
                           t0 + it);
                work.nested_rows_updated += rows_[static_cast<std::size_t>(seat)];
            }
            if (it >= first && (it - first) % check == 0 && it < max_iterations) {
                finish();
                ++checks_;
                if (accept()) {
                    accepted_early_ = true;
                    break;
                }
            }
        }
        if (!accepted_early_ || refinish) finish();
        ++work.nested_solves;
        work.nested_iterations += static_cast<std::uint64_t>(it);
        work.nested_histories += backup_.visits() - before;
        if (std::isnan(gap_)) {
            ++work.nested_unreached;
        } else {
            work.nested_gap_max = std::max(work.nested_gap_max, gap_);
            work.nested_gap_sum += gap_;
            work.nested_gap_last = gap_;
        }
        iterations_ = it;
        return gap_;
    }

    const BoundaryState& state() const noexcept { return *state_; }
    const Forest<R>& forest() const noexcept { return forest_; }
    const std::vector<double>& values(int s) const noexcept { return values_[s]; }
    const std::vector<double>& best(int s) const noexcept { return best_[s]; }
    const std::vector<double>& mass(int s) const noexcept { return mass_[s]; }  // with rescaled ranges
    const std::vector<double>& policy() const noexcept { return policy_; }     // average, local rows
    double gap() const noexcept { return gap_; }
    int iterations() const noexcept { return iterations_; }

    // Complete-strategy averaging (CFR-D style, the primary deployment): add this solve's policy for
    // `seat`'s rows with realization weights x_seat(I) = own reach of I under the complete profile of the
    // update (the type's entry reach `range[entry type]`, then the solve's continuation policy along the own
    // sequence), with the PDCFR+ average fade of the outer round:
    //     A(I, a) <- fade * A(I, a) + sigma_sub(a | I) * x_seat(I).
    // The product is formed along the global parent chain in the same order as a brute-force complete-profile
    // average, so the two agree bitwise. Zero weight contributes exactly zero; rows whose total weight stays
    // zero deploy uniformly (normalize_policy, the convention of #67/#73 for unobserved rows) and have zero
    // own reach under the averaged profile, so their behaviour cannot affect any payoff.
    void accumulate(int seat, double fade, const double* range) {
        if (accumulated_.empty()) accumulated_.assign(forest_.rows() * w(), 0.);
        const auto& seats = forest_.seats();
        const auto& parents = forest_.parents();
        const auto& entry = forest_.entry_type();
        for (std::size_t i = 0; i < forest_.rows(); ++i) {
            if (seats[i] != seat) continue;
            const Sequence s = parents[i];
            own_[i] = s.info >= 0 ? own_[static_cast<std::size_t>(s.info)] *
                                        policy_[static_cast<std::size_t>(s.info) * w() + static_cast<std::size_t>(s.action)]
                                  : range[entry[i]];
            for (std::size_t a = 0; a < w(); ++a)
                accumulated_[i * w() + a] = fade * accumulated_[i * w() + a] + policy_[i * w() + a] * own_[i];
        }
    }

    // S5b: the opponent's typed counterfactual best-response values against `seat`'s current continuation policy, with
    // `seat`'s raw (unscaled) range at the root and the opponent's own reach excluded (out[types of 1 - seat]). These
    // are linear in `seat`'s realization below the root, so their realization-weighted running average bounds the
    // opponent's typed values against the averaged continuation from above (convexity of the max). Scratch only.
    void opponent_values(int seat, const double* range, double* out) {
        const BoundaryState& b = *state_;
        commit_entry_.assign(2 * b.histories(), 1.);
        for (std::size_t h = 0; h < b.histories(); ++h)
            commit_entry_[2 * h + static_cast<std::size_t>(seat)] = range[b.history_type[seat][h]];
        backup_.typed_best_response(policy_.data(), 1 - seat, commit_entry_.data(), out,
                                    static_cast<std::size_t>(b.types[1 - seat]));
    }

    // Accumulated numerators into a global array (rows of this forest), marking those rows.
    void accumulated_global(double* global, std::uint8_t* mask) const {
        for (std::size_t i = 0; i < forest_.rows(); ++i) {
            const auto g = static_cast<std::size_t>(forest_.global_of()[i]);
            mask[g] = 1;
            for (std::size_t a = 0; a < w(); ++a) global[g * w() + a] = accumulated_.empty() ? 0. : accumulated_[i * w() + a];
        }
    }

    // Checkpoint: everything that determines later results (accumulator, last solve's outputs).
    void save(std::vector<double>& out) const {
        const std::size_t n = forest_.rows() * w();
        out.push_back(static_cast<double>(iterations_));
        out.push_back(gap_);
        out.push_back(value_);
        out.push_back(suspense_);
        out.push_back(accumulated_.empty() ? 0. : 1.);
        for (std::size_t k = 0; k < n; ++k) out.push_back(accumulated_.empty() ? 0. : accumulated_[k]);
        out.insert(out.end(), policy_.begin(), policy_.end());
        for (int s = 0; s < 2; ++s)
            for (const auto* v : {&values_[s], &best_[s], &mass_[s], &range_[s]}) out.insert(out.end(), v->begin(), v->end());
    }
    const double* load(const double* in) {
        const std::size_t n = forest_.rows() * w();
        iterations_ = static_cast<int>(*in++);
        gap_ = *in++;
        value_ = *in++;
        suspense_ = *in++;
        const bool present = *in++ != 0.;
        if (present) accumulated_.assign(in, in + n);
        else accumulated_.clear();
        in += n;
        std::copy_n(in, n, policy_.begin());
        in += n;
        for (int s = 0; s < 2; ++s)
            for (auto* v : {&values_[s], &best_[s], &mass_[s], &range_[s]}) {
                std::copy_n(in, v->size(), v->begin());
                in += v->size();
            }
        return in;
    }
    std::size_t continuation_average_bytes() const noexcept { return forest_.rows() * w() * sizeof(double); }
    std::size_t accumulated_allocated_bytes() const noexcept { return accumulated_.capacity() * sizeof(double); }

    // Write the normalized accumulated (CFR-D) continuation into a global profile.
    void deploy_accumulated(double* global) {
        if (accumulated_.empty()) accumulated_.assign(forest_.rows() * w(), 0.);
        std::vector<double> p(forest_.rows() * w());
        normalize_policy(accumulated_.data(), p.data(), forest_.counts().data(), forest_.rows(), w());
        for (std::size_t i = 0; i < forest_.rows(); ++i)
            std::copy_n(p.data() + i * w(), w(), global + static_cast<std::size_t>(forest_.global_of()[i]) * w());
    }

    // Write the average continuation policy into a global profile.
    void deploy(double* global) const noexcept {
        for (std::size_t i = 0; i < forest_.rows(); ++i)
            std::copy_n(policy_.data() + i * w(), w(), global + static_cast<std::size_t>(forest_.global_of()[i]) * w());
    }

    std::size_t topology_bytes() const noexcept { return forest_.bytes() + backup_.topology_bytes(); }
    std::size_t strategic_bytes() const noexcept { return table_.bytes() + (oracle_ ? continuation_average_bytes() : 0); }
    void set_oracle(bool oracle) noexcept { oracle_ = oracle; }
    std::size_t scratch_bytes() const noexcept {
        std::size_t b = (q_.capacity() + weighted_.capacity() + policy_.capacity() + own_.capacity() + entry_.capacity()) *
                        sizeof(double) + backup_.scratch_bytes();
        for (int s = 0; s < 2; ++s)
            b += (best_[s].capacity() + mass_[s].capacity() + values_[s].capacity() + range_[s].capacity()) * sizeof(double);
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

    void finish() {
        const auto view = table_.view();
        normalize_policy(view.average, policy_.data(), forest_.counts().data(), forest_.rows(), w());
        evaluate_policy();
    }

    // Typed best responses of both seats against policy_ at the current ranges, masses, values and the gap.
    void evaluate_policy() {
        const BoundaryState& b = *state_;
        double total = 0., joint = 0.;
        for (int s = 0; s < 2; ++s) {
            backup_.typed_best_response(policy_.data(), s, entry_.data(), best_[s].data(), best_[s].size());
            std::fill(mass_[s].begin(), mass_[s].end(), 0.);
            for (std::size_t h = 0; h < b.histories(); ++h)
                mass_[s][static_cast<std::size_t>(b.history_type[s][h])] +=
                    b.chance[h] * entry_[2 * h + static_cast<std::size_t>(1 - s)];
            for (std::size_t t = 0; t < best_[s].size(); ++t) {
                values_[s][t] = mass_[s][t] > 0. ? best_[s][t] / mass_[s][t] : 0.;
                total += range_[s][t] * best_[s][t];  // each seat's best-response value, own range weighted
            }
        }
        for (std::size_t h = 0; h < b.histories(); ++h) joint += b.chance[h] * entry_[2 * h] * entry_[2 * h + 1];
        gap_ = joint > 0. ? total / joint : std::numeric_limits<double>::quiet_NaN();
        double upper = 0.;
        for (std::size_t t = 0; t < best_[0].size(); ++t) upper += range_[0][t] * best_[0][t];
        value_ = joint > 0. ? upper / joint : std::numeric_limits<double>::quiet_NaN();
        suspense_ = 0.;
        for (int s = 0; s < 2; ++s) {
            double lo = std::numeric_limits<double>::infinity(), hi = -lo;
            for (std::size_t t = 0; t < values_[s].size(); ++t)
                if (mass_[s][t] > 0.) {
                    lo = std::min(lo, values_[s][t]);
                    hi = std::max(hi, values_[s][t]);
                }
            if (hi >= lo) suspense_ = std::max(suspense_, hi - lo);
        }
    }

    const BoundaryState* state_;
    Forest<R> forest_;
    Backup<R, M> backup_;
    StrategicTable table_;
    PredictiveDcfrPlus schedule_{2.3, 0., 5};
    std::vector<double> q_, weighted_, policy_, own_, entry_, accumulated_, commit_entry_;
    std::vector<double> best_[2], mass_[2], values_[2], range_[2];
    std::uint64_t rows_[2] = {0, 0};
    double gap_ = 0.;
    int iterations_ = 0;
    std::uint64_t last_provisional_ = 0;
    std::uint64_t checks_ = 0;
    bool accepted_early_ = false;
    bool oracle_ = true;
    double value_ = std::numeric_limits<double>::quiet_NaN();
    double suspense_ = 0.;
};

// ------------------------------------------------------------------------------------------------
// (3) Independently solved continuation-equilibrium boundary (native nested PDCFR+ per request).
template <GameRules R, bool M>
class NestedEquilibrium {
public:
    static constexpr bool history_resolved = false;

    NestedEquilibrium(const Forest<R>& prefix, const double*, const SearchConfig& cfg)
        : cfg_(cfg), prefix_(&prefix), base_(prefix.boundary().data()) {
        solvers_.reserve(prefix.boundary().size());
        for (std::size_t b = 0; b < prefix.boundary().size(); ++b) {
            solvers_.push_back(std::make_unique<ContinuationSolver<R, M>>(prefix, b));
            solvers_.back()->set_oracle(cfg.oracle);
            setup_.setup_histories += solvers_.back()->forest().setup_visits();
        }
        cache_.resize(prefix.boundary().size());
        records_.resize(prefix.boundary().size());
        commitments_.resize(prefix.boundary().size());
        current_solve_.assign(prefix.boundary().size(), -1);
        accumulate_.assign(prefix.boundary().size(), 1);
        if (cfg_.forget || cfg_.neural) cfg_.nested_cache = false;  // a range cache is a stored continuation
        if (cfg_.neural && cfg_.try_reuse) cfg_.try_reuse = false;   // the network replaces the stored continuation
        neural_.resize(prefix.boundary().size());
    }

    // S6: the network provider (called once per seat-update batch when cfg.neural).
    void set_neural(NeuralProvider provider) { provider_ = std::move(provider); }
    // S7a: an observer of every search batch (state, ranges; outputs unused), for context collection. It sees exactly
    // the requests of every seat update and changes nothing.
    void set_observer(NeuralProvider observer) { observer_ = std::move(observer); }
    // Global rows of boundary state k's continuation forest, in local order (the provider's policy layout).
    const std::vector<std::int32_t>& continuation_rows(std::size_t k) const { return solvers_[k]->forest().global_of(); }

    void evaluate(std::span<const BoundaryRequest> batch, std::span<BoundaryResponse> out, Work& work) {
        record_batch(batch, work);
        if (observer_ && allow_provisional_) {
            std::vector<NeuralQuery> seen;
            for (const auto& r : batch)
                seen.push_back(NeuralQuery{static_cast<std::int32_t>(r.state - base_), {r.range[0], r.range[1]}, nullptr,
                                           {nullptr, nullptr}});
            observer_(seen);
        }
        reconstruct(batch, work);
        for (std::size_t k = 0; k < batch.size(); ++k) {
            auto& solver = solve(batch[k], work);
            const auto j = static_cast<std::size_t>(batch[k].state - base_);
            if (neural_[j].use_values) {
                ++work.neural_values_used;
                for (int s = 0; s < 2; ++s) std::copy(neural_[j].values[s].begin(), neural_[j].values[s].end(), out[k].values[s]);
            } else {
                for (int s = 0; s < 2; ++s) std::copy(solver.values(s).begin(), solver.values(s).end(), out[k].values[s]);
            }
        }
        for (const auto& r : batch) neural_[static_cast<std::size_t>(r.state - base_)].clear();  // transient
    }

    // Deployment solves leave the search state untouched: the last solves and the reuse cache are restored
    // afterwards, so sampling a deployment never changes later search results or work counts.
    void deploy(std::span<const BoundaryRequest> batch, double* global, Work& work) {
        record_batch(batch, work);
        const auto snapshot = save();
        allow_provisional_ = false;  // deployments always solve, in every arm
        for (const auto& request : batch) solve(request, work).deploy(global);
        allow_provisional_ = true;
        load(snapshot.data(), snapshot.size());
    }

    // Outer round of the coming seat updates (S4 tolerance schedules).
    void set_round(std::int64_t t) noexcept { round_ = t; }

    // S5-0 evaluation log (instrumentation only; not part of the checkpoint): one entry per evaluation used by a seat
    // update. kind: 0 reuse accepted (gap <= tau), 1 fresh solve accepted early (gap <= tau at a check), 2 fresh solve
    // run to the maximum with final gap <= tau (satisfied), 3 ... with final gap > tau (budget exhausted: used anyway),
    // 4 ... without a tolerance test, 5 unreached public state (gap undefined), 6 cache hit (identical ranges),
    // 7 neural reconstruction accepted (S6).
    struct LogEntry {
        std::int32_t round, observation, iterations;
        std::int8_t kind;
        double gap, tolerance;
    };
    const std::vector<LogEntry>& log() const noexcept { return log_; }

    // Per boundary state: how the last evaluation was obtained (S4 inspection; part of the checkpoint).
    struct Record {
        int mode = -1;          // -1 none, 0 fresh solve to the maximum, 1 fresh solve accepted early, 2 reuse, 3 cache, 4 neural
        int iterations = 0;     // nested iterations of the last fresh solve
        int needed = 0;         // iterations the last fresh solve needed
        double gap = std::numeric_limits<double>::quiet_NaN();
        double trembled = std::numeric_limits<double>::quiet_NaN();
        double value = std::numeric_limits<double>::quiet_NaN();
        double previous_value = std::numeric_limits<double>::quiet_NaN();
        double signal = std::numeric_limits<double>::quiet_NaN();
        double joint = 0.;      // absolute joint mass sum_h c x0 x1 at the evaluation
        int initial = 0;        // chosen initial budget
        int tried_reuse = 0;
        std::vector<double> last[2];  // normalized ranges of the last fresh solve
    };
    const Record& record(std::size_t b) const { return records_[b]; }

    // After seat `seat`'s update in outer round `at`: accumulate the solves used by that update (CFR-D).
    void accumulate(std::span<const BoundaryRequest> batch, int seat, std::int64_t at) {
        const double fade = int_power((static_cast<double>(at) - 1.) / static_cast<double>(at), 5);
        for (const auto& request : batch) {
            const auto k = static_cast<std::size_t>(request.state - base_);
            if (cfg_.replay_log)
                updates_.push_back(ReplayUpdate{static_cast<std::int32_t>(at), static_cast<std::int8_t>(seat),
                                                static_cast<std::int32_t>(k), current_solve_[k],
                                                std::vector<double>(request.range[seat], request.range[seat] + request.state->types[seat])});
            if (cfg_.oracle && accumulate_[k]) solvers_[k]->accumulate(seat, fade, request.range[seat]);
            if (cfg_.commitments) {
                auto& c = commitments_[k];
                auto& bound = c.bound[seat];
                bound.resize(static_cast<std::size_t>(request.state->types[1 - seat]), 0.);
                commit_scratch_.resize(bound.size());
                solvers_[k]->opponent_values(seat, request.range[seat], commit_scratch_.data());
                for (std::size_t t = 0; t < bound.size(); ++t) bound[t] = fade * bound[t] + commit_scratch_[t];
                c.weight[seat] = fade * c.weight[seat] + 1.;
            }
            if (cfg_.forget) solvers_[k]->forget();
        }
    }
    // S6 candidate log (instrumentation, not checkpointed): every reconstructed continuation checked exactly.
    struct NeuralEntry {
        std::int32_t round, observation;
        double gap, discrepancy, joint;
        std::int8_t accepted;
    };
    const std::vector<NeuralEntry>& neural_log() const noexcept { return neural_log_; }
    // S6: peak transient bytes of the reconstruction buffers of one batch.
    std::size_t neural_peak_bytes() const noexcept { return neural_peak_bytes_; }

    // S5b compact commitment of boundary state k for `seat`'s continuation: the running bound (numerator) on the
    // opponent's typed counterfactual values and its weight; bound / weight >= the values against the deployed average.
    struct Commitment {
        std::vector<double> bound[2];  // [seat][types of 1 - seat]
        double weight[2] = {0., 0.};
    };
    const Commitment& commitment(std::size_t k) const { return commitments_[k]; }
    std::size_t commitment_bytes() const noexcept {
        std::size_t b = 0;
        for (const auto& c : commitments_) b += (c.bound[0].size() + c.bound[1].size() + 2) * sizeof(double);
        return b;
    }

    // S5 restriction of the materialized accumulation to some boundary states (query-time deployment).
    void set_accumulation(const std::vector<std::uint8_t>& mask) {
        if (mask.size() != accumulate_.size()) throw std::invalid_argument("one flag per boundary state");
        accumulate_ = mask;
    }

    // S5a: recompute the continuation average from the replay log into a global profile (bitwise equal to the
    // materialized oracle). Scratch solvers are separate from the search's; every logged solve is re-run once.
    void replay_deploy(double* global, Work& work) {
        if (!cfg_.replay_log) throw std::logic_error("replay needs replay_log");
        std::vector<std::unique_ptr<ContinuationSolver<R, M>>> scratch(solvers_.size());
        std::vector<std::int32_t> at_solve(solvers_.size(), -1);
        auto get = [&](std::size_t k) -> ContinuationSolver<R, M>& {
            if (!scratch[k]) scratch[k] = std::make_unique<ContinuationSolver<R, M>>(*prefix_, k);
            return *scratch[k];
        };
        for (const auto& u : updates_) {
            const auto k = static_cast<std::size_t>(u.state);
            auto& solver = get(k);
            if (u.solve < 0) throw std::logic_error("replay update without a solve");
            if (at_solve[k] != u.solve) {
                const auto& sv = solves_[static_cast<std::size_t>(u.solve)];
                SearchConfig c{sv.iterations, 0., 0, false};
                solver.solve(sv.range[0].data(), sv.range[1].data(), c, work);
                at_solve[k] = u.solve;
            }
            const double fade = int_power((static_cast<double>(u.round) - 1.) / static_cast<double>(u.round), 5);
            solver.accumulate(u.seat, fade, u.range.data());
        }
        for (std::size_t k = 0; k < solvers_.size(); ++k) get(k).deploy_accumulated(global);
        replay_scratch_bytes_ = 0;
        for (const auto& sv : scratch)
            if (sv) replay_scratch_bytes_ += sv->topology_bytes() + sv->strategic_bytes() + sv->scratch_bytes();
    }

    // Stored bytes of the replay log (solves, updates) and of the allocated materialized accumulators.
    std::size_t replay_log_bytes() const noexcept {
        std::size_t b = 0;
        for (const auto& s : solves_) b += 2 * sizeof(std::int32_t) + (s.range[0].size() + s.range[1].size()) * sizeof(double);
        for (const auto& u : updates_) b += 3 * sizeof(std::int32_t) + 1 + u.range.size() * sizeof(double);
        return b;
    }
    std::size_t replay_solves() const noexcept { return solves_.size(); }
    std::size_t replay_updates() const noexcept { return updates_.size(); }
    std::size_t replay_scratch_bytes() const noexcept { return replay_scratch_bytes_; }
    std::size_t accumulated_allocated_bytes() const noexcept {
        std::size_t b = 0;
        for (const auto& s : solvers_) b += s->accumulated_allocated_bytes();
        return b;
    }

    void deploy_accumulated(double* global) {
        for (auto& s : solvers_) s->deploy_accumulated(global);
    }

    void accumulated_global(double* global, std::uint8_t* mask) const {
        for (const auto& s : solvers_) s->accumulated_global(global, mask);
    }

    // ORACLE storage: a fully materialized continuation average, one [rows x width] table per boundary
    // state, i.e. every row below the horizon. It is not a bounded-memory construction.
    std::size_t continuation_average_bytes() const noexcept {
        if (!cfg_.oracle) return 0;
        std::size_t b = 0;
        for (const auto& s : solvers_) b += s->continuation_average_bytes();
        return b;
    }

    // Checkpoint: accumulators, last solves and the reuse cache (bitwise resume, identical work counts).
    std::vector<double> save() const {
        std::vector<double> out;
        for (std::size_t k = 0; k < solvers_.size(); ++k) {
            solvers_[k]->save(out);
            out.push_back(cache_[k].valid ? 1. : 0.);
            for (int s = 0; s < 2; ++s) {
                const auto t = static_cast<std::size_t>(solvers_[k]->state().types[s]);
                for (std::size_t j = 0; j < t; ++j) out.push_back(cache_[k].valid ? cache_[k].range[s][j] : 0.);
            }
            const Record& r = records_[k];
            for (double x : {static_cast<double>(r.mode), static_cast<double>(r.iterations), static_cast<double>(r.needed),
                             r.gap, r.trembled, r.value, r.previous_value, r.signal, r.joint,
                             static_cast<double>(r.initial), static_cast<double>(r.tried_reuse)})
                out.push_back(x);
            for (int s = 0; s < 2; ++s) {
                const auto t = static_cast<std::size_t>(solvers_[k]->state().types[s]);
                out.push_back(r.last[s].empty() ? 0. : 1.);
                for (std::size_t j = 0; j < t; ++j) out.push_back(r.last[s].empty() ? 0. : r.last[s][j]);
            }
        }
        out.push_back(accepted_error_);
        out.push_back(static_cast<double>(round_));
        // replay log (S5a): part of the checkpoint when enabled
        for (const auto c : current_solve_) out.push_back(static_cast<double>(c));
        out.push_back(static_cast<double>(solves_.size()));
        for (const auto& sv : solves_) {
            out.push_back(static_cast<double>(sv.state));
            out.push_back(static_cast<double>(sv.iterations));
            for (int s = 0; s < 2; ++s) out.insert(out.end(), sv.range[s].begin(), sv.range[s].end());
        }
        out.push_back(static_cast<double>(updates_.size()));
        for (const auto& u : updates_) {
            for (double x : {static_cast<double>(u.round), static_cast<double>(u.seat), static_cast<double>(u.state),
                             static_cast<double>(u.solve)})
                out.push_back(x);
            out.insert(out.end(), u.range.begin(), u.range.end());
        }
        // S5b commitments: part of the checkpoint when enabled
        if (cfg_.commitments)
            for (const auto& c : commitments_)
                for (int s = 0; s < 2; ++s) {
                    out.push_back(static_cast<double>(c.bound[s].size()));
                    out.insert(out.end(), c.bound[s].begin(), c.bound[s].end());
                    out.push_back(c.weight[s]);
                }
        return out;
    }
    void load(const double* in, std::size_t size) {
        const double* begin = in;
        for (std::size_t k = 0; k < solvers_.size(); ++k) {
            in = solvers_[k]->load(in);
            cache_[k].valid = *in++ != 0.;
            for (int s = 0; s < 2; ++s) {
                const auto t = static_cast<std::size_t>(solvers_[k]->state().types[s]);
                cache_[k].range[s].assign(in, in + t);
                in += t;
            }
            Record& r = records_[k];
            r.mode = static_cast<int>(*in++);
            r.iterations = static_cast<int>(*in++);
            r.needed = static_cast<int>(*in++);
            r.gap = *in++;
            r.trembled = *in++;
            r.value = *in++;
            r.previous_value = *in++;
            r.signal = *in++;
            r.joint = *in++;
            r.initial = static_cast<int>(*in++);
            r.tried_reuse = static_cast<int>(*in++);
            for (int s = 0; s < 2; ++s) {
                const auto t = static_cast<std::size_t>(solvers_[k]->state().types[s]);
                const bool present = *in++ != 0.;
                if (present) r.last[s].assign(in, in + t);
                else r.last[s].clear();
                in += t;
            }
        }
        accepted_error_ = *in++;
        round_ = static_cast<std::int64_t>(*in++);
        for (auto& c : current_solve_) c = static_cast<std::int32_t>(*in++);
        solves_.resize(static_cast<std::size_t>(*in++));
        for (auto& sv : solves_) {
            sv.state = static_cast<std::int32_t>(*in++);
            sv.iterations = static_cast<std::int32_t>(*in++);
            for (int s = 0; s < 2; ++s) {
                const auto t = static_cast<std::size_t>(solvers_[static_cast<std::size_t>(sv.state)]->state().types[s]);
                sv.range[s].assign(in, in + t);
                in += t;
            }
        }
        updates_.resize(static_cast<std::size_t>(*in++));
        for (auto& u : updates_) {
            u.round = static_cast<std::int32_t>(*in++);
            u.seat = static_cast<std::int8_t>(*in++);
            u.state = static_cast<std::int32_t>(*in++);
            u.solve = static_cast<std::int32_t>(*in++);
            const auto t = static_cast<std::size_t>(solvers_[static_cast<std::size_t>(u.state)]->state().types[u.seat]);
            u.range.assign(in, in + t);
            in += t;
        }
        if (cfg_.commitments)
            for (auto& c : commitments_)
                for (int s = 0; s < 2; ++s) {
                    const auto t = static_cast<std::size_t>(*in++);
                    c.bound[s].assign(in, in + t);
                    in += t;
                    c.weight[s] = *in++;
                }
        if (static_cast<std::size_t>(in - begin) != size) throw std::invalid_argument("evaluator checkpoint has the wrong size");
    }

    const ContinuationSolver<R, M>& solver(std::size_t b) const { return *solvers_[b]; }
    ContinuationSolver<R, M>& solver(std::size_t b) { return *solvers_[b]; }
    std::size_t size() const noexcept { return solvers_.size(); }
    const SearchConfig& config() const noexcept { return cfg_; }
    Work setup() const noexcept { return setup_; }

    std::size_t topology_bytes() const noexcept {
        std::size_t b = 0;
        for (const auto& s : solvers_) b += s->topology_bytes();
        return b;
    }
    std::size_t strategic_bytes() const noexcept {
        std::size_t b = 0;
        for (const auto& s : solvers_) b += s->strategic_bytes();
        return b;
    }
    std::size_t scratch_bytes() const noexcept {
        std::size_t b = 0;
        for (const auto& s : solvers_) b += s->scratch_bytes();
        for (const auto& c : cache_) b += (c.range[0].capacity() + c.range[1].capacity()) * sizeof(double);
        return b;
    }
    std::size_t bytes() const noexcept { return topology_bytes() + strategic_bytes() + scratch_bytes(); }

private:
    struct Cache {
        bool valid = false;
        std::vector<double> range[2];
    };

    ContinuationSolver<R, M>& solve(const BoundaryRequest& request, Work& work) {
        const BoundaryState& b = *request.state;
        const auto k = static_cast<std::size_t>(&b - base_);
        if (k >= solvers_.size() || &solvers_[k]->state() != &b) throw std::logic_error("request for a foreign boundary state");
        Cache& c = cache_[k];
        bool hit = cfg_.nested_cache && c.valid;
        for (int s = 0; s < 2 && hit; ++s)
            hit = std::equal(c.range[s].begin(), c.range[s].end(), request.range[s],
                             [](double a, double x) { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(x); });
        if (hit) {
            ++work.cache_hits;
            if (cfg_.budget_rule >= 0) records_[k].mode = 3;
            note(b, 6, solvers_[k]->gap(), 0., 0, work);
            return *solvers_[k];
        }
        if (cfg_.budget_rule >= 0) return adaptive(request, k, work);
        if (cfg_.provisional_tolerance > 0. && allow_provisional_ && solvers_[k]->has_solution()) {
            const double gap = solvers_[k]->provisional(request.range[0], request.range[1], work);
            if (gap <= cfg_.provisional_tolerance) {  // NaN (unreached public state) is rejected
                ++work.provisional_accepted;
                note(b, 0, gap, cfg_.provisional_tolerance, 0, work);
                for (int s = 0; s < 2; ++s) c.range[s].assign(request.range[s], request.range[s] + b.types[s]);
                c.valid = true;
                return *solvers_[k];
            }
            work.provisional_wasted += solvers_[k]->last_provisional();
        }
        solvers_[k]->solve(request.range[0], request.range[1], cfg_, work);
        logged_solve(k, request);
        {
            const auto& sv = *solvers_[k];
            const double tol = cfg_.nested_tolerance;
            note(b, sv.accepted_early() ? 1 : at_maximum(sv.gap(), tol), sv.gap(), tol, sv.iterations(), work);
        }
        for (int s = 0; s < 2; ++s) c.range[s].assign(request.range[s], request.range[s] + b.types[s]);
        c.valid = true;
        return *solvers_[k];
    }

    // S6 transient reconstruction buffers of one seat update (cleared after the batch commits).
    struct Neural {
        bool ready = false;
        bool use_values = false;
        std::vector<double> policy, values[2];
        void clear() {
            ready = use_values = false;
            policy = {};
            values[0] = {};
            values[1] = {};
        }
        std::size_t bytes() const noexcept { return (policy.capacity() + values[0].capacity() + values[1].capacity()) * sizeof(double); }
    };

    void reconstruct(std::span<const BoundaryRequest> batch, Work& work) {
        if (!cfg_.neural || !allow_provisional_ || cfg_.budget_rule < 0) return;
        if (!provider_) throw std::logic_error("neural mode needs a provider (set_neural)");
        std::vector<NeuralQuery> queries;
        queries.reserve(batch.size());
        std::size_t bytes = 0;
        for (const auto& request : batch) {
            const auto k = static_cast<std::size_t>(request.state - base_);
            auto& n = neural_[k];
            const auto& f = solvers_[k]->forest();
            n.policy.assign(f.rows() * static_cast<std::size_t>(f.width()), 0.);
            for (int s = 0; s < 2; ++s) n.values[s].assign(static_cast<std::size_t>(request.state->types[s]), 0.);
            n.ready = true;
            n.use_values = false;
            queries.push_back(NeuralQuery{static_cast<std::int32_t>(k), {request.range[0], request.range[1]}, n.policy.data(),
                                          {n.values[0].data(), n.values[1].data()}});
            bytes += n.bytes();
        }
        provider_(queries);
        ++work.neural_calls;
        work.neural_queries += queries.size();
        work.neural_batch_max = std::max<std::uint64_t>(work.neural_batch_max, queries.size());
        neural_peak_bytes_ = std::max(neural_peak_bytes_, bytes);
    }

    // Value-head discrepancy against the candidate's exact typed best-response values, weighted like the gap:
    // sum_s sum_t range_s(t) mass_s(t) |v_net - v_br| / joint (rescaled ranges, conditional values).
    double value_discrepancy(const ContinuationSolver<R, M>& solver, const Neural& n, const BoundaryRequest& request) const {
        const BoundaryState& b = *request.state;
        double top[2] = {0., 0.};
        for (int s = 0; s < 2; ++s)
            for (std::int32_t t = 0; t < b.types[s]; ++t) top[s] = std::max(top[s], request.range[s][t]);
        double joint = 0., d = 0.;
        for (std::size_t h = 0; h < b.histories(); ++h)
            joint += b.chance[h] * (top[0] > 0. ? request.range[0][b.history_type[0][h]] / top[0] : 0.) *
                     (top[1] > 0. ? request.range[1][b.history_type[1][h]] / top[1] : 0.);
        for (int s = 0; s < 2; ++s)
            for (std::int32_t t = 0; t < b.types[s]; ++t) {
                const auto u = static_cast<std::size_t>(t);
                const double x = top[s] > 0. ? request.range[s][t] / top[s] : 0.;
                if (solver.mass(s)[u] > 0.) d += x * solver.mass(s)[u] * std::abs(n.values[s][u] - solver.values(s)[u]);
            }
        return joint > 0. ? d / joint : std::numeric_limits<double>::quiet_NaN();
    }

    double tolerance() const noexcept {
        if (cfg_.accept_tolerance <= 0.) return 0.;
        if (cfg_.error_budget > 0. && accepted_error_ >= cfg_.error_budget) return 0.;
        const double t = static_cast<double>(std::max<std::int64_t>(round_, 1));
        return cfg_.tolerance_power > 0. ? cfg_.accept_tolerance * std::pow(t, -cfg_.tolerance_power) : cfg_.accept_tolerance;
    }

    // Budget signal of a rule (computable from current and previously computed quantities only).
    double signal(const BoundaryRequest& request, std::size_t k) const {
        const Record& r = records_[k];
        const BoundaryState& b = *request.state;
        switch (cfg_.budget_rule) {
        case 2: {  // range change: max over seats of the total variation since the last fresh solve
            if (r.last[0].empty()) return std::numeric_limits<double>::infinity();
            double tv = 0.;
            for (int s = 0; s < 2; ++s) {
                double total = 0.;
                for (std::int32_t t = 0; t < b.types[s]; ++t) total += request.range[s][t];
                double d = 0.;
                for (std::int32_t t = 0; t < b.types[s]; ++t)
                    d += std::abs((total > 0. ? request.range[s][t] / total : 0.) - r.last[s][static_cast<std::size_t>(t)]);
                tv = std::max(tv, d / 2.);
            }
            return tv;
        }
        case 3:  // surprise: change of the conditional value between the last two evaluations
            return std::isnan(r.value) || std::isnan(r.previous_value) ? std::numeric_limits<double>::infinity()
                                                                       : std::abs(r.value - r.previous_value);
        case 4:  // suspense: spread of the typed conditional values at the last evaluation
            return solvers_[k]->has_solution() ? solvers_[k]->suspense() : std::numeric_limits<double>::infinity();
        case 5: {  // fragility: counterfactual-mass share of (near) zero-range types at the current ranges
            double share = 0.;
            for (int s = 0; s < 2; ++s) {
                double top = 0., all = 0., weak = 0.;
                for (std::int32_t t = 0; t < b.types[s]; ++t) top = std::max(top, request.range[s][t]);
                for (std::int32_t t = 0; t < b.types[s]; ++t) {
                    all += request.mass[s][t];
                    if (request.range[s][t] <= 1e-3 * top) weak += request.mass[s][t];
                }
                share = std::max(share, all > 0. ? weak / all : 0.);
            }
            return share;
        }
        default:
            return 0.;
        }
    }

    bool acceptable(ContinuationSolver<R, M>& solver, double tau, Work& work, Record& r) {
        const double g = solver.gap();
        if (!(tau > 0. && g <= tau)) return false;  // NaN (unreached) never accepted
        if (cfg_.tremble != 0.) {
            r.trembled = solver.trembled_gap(cfg_.tremble, work);
            if (!(r.trembled <= cfg_.tremble_tolerance)) {
                ++work.tremble_rejections;
                return false;
            }
        }
        return true;
    }

    ContinuationSolver<R, M>& adaptive(const BoundaryRequest& request, std::size_t k, Work& work) {
        const BoundaryState& b = *request.state;
        auto& solver = *solvers_[k];
        Record& r = records_[k];
        const double tau = allow_provisional_ ? tolerance() : 0.;
        double joint = 0.;
        for (std::size_t h = 0; h < b.histories(); ++h)
            joint += b.chance[h] * request.range[0][b.history_type[0][h]] * request.range[1][b.history_type[1][h]];
        bool calm;
        int initial;
        if (cfg_.budget_rule == 0) {
            calm = cfg_.try_reuse;
            initial = cfg_.budget_low;
            r.signal = 0.;
        } else if (cfg_.budget_rule == 1) {  // previous gap: reuse when the last evaluation was well inside tau
            calm = !std::isnan(r.gap) && r.gap <= tau / 2.;
            initial = std::clamp(r.needed > 0 ? r.needed : cfg_.budget_low, cfg_.budget_low, cfg_.nested_iterations);
            r.signal = r.gap;
        } else {
            r.signal = signal(request, k);
            calm = r.signal <= cfg_.signal_threshold;
            initial = calm ? cfg_.budget_low : cfg_.budget_high;
        }
        r.initial = initial;
        r.tried_reuse = 0;
        r.trembled = std::numeric_limits<double>::quiet_NaN();
        auto keep = [&](int mode) {
            Cache& c = cache_[k];
            for (int s = 0; s < 2; ++s) c.range[s].assign(request.range[s], request.range[s] + b.types[s]);
            c.valid = true;
            r.mode = mode;
            r.gap = solver.gap();
            r.previous_value = r.value;
            r.value = solver.value();
            r.joint = joint;
        };
        if (calm && tau > 0. && solver.has_solution() && allow_provisional_) {
            r.tried_reuse = 1;
            solver.provisional(request.range[0], request.range[1], work);
            if (acceptable(solver, tau, work, r)) {
                ++work.provisional_accepted;
                const double e = solver.gap() * joint;
                work.accepted_error += e;
                accepted_error_ += e;
                keep(2);
                note(b, 0, solver.gap(), tau, 0, work);
                return solver;
            }
            work.provisional_wasted += solver.last_provisional();
        }
        Neural& n = neural_[k];
        if (n.ready && tau > 0.) {  // S6: the reconstructed continuation, checked exactly before any solve
            solver.candidate(n.policy.data(), request.range[0], request.range[1], work);
            ++work.neural_candidates;
            bool ok = acceptable(solver, tau, work, r);
            const double gap = solver.gap();
            const double d = value_discrepancy(solver, n, request);  // instrumentation in every neural mode
            if (ok && cfg_.neural_values && !(d <= tau)) {
                ok = false;
                ++work.neural_value_rejections;
            }
            neural_log_.push_back(NeuralEntry{static_cast<std::int32_t>(round_), b.observation, gap, d, joint,
                                              static_cast<std::int8_t>(ok)});
            if (ok) {
                ++work.neural_accepted;
                const double e = solver.gap() * joint;
                work.accepted_error += e;
                accepted_error_ += e;
                n.use_values = cfg_.neural_values;
                keep(4);
                note(b, 7, solver.gap(), tau, 0, work);
                return solver;
            }
            work.provisional_wasted += solver.last_provisional();
        }
        const int first = tau > 0. ? std::min(initial, cfg_.nested_iterations) : std::numeric_limits<int>::max();
        const WarmStart warm{n.ready ? n.policy.data() : nullptr, cfg_.neural_regret_scale, cfg_.neural_clock};
        solver.solve_adaptive(request.range[0], request.range[1], cfg_.nested_iterations, first,
                              std::max(1, cfg_.budget_check), [&] { return acceptable(solver, tau, work, r); }, work,
                              false, n.ready && cfg_.neural_init ? &warm : nullptr);
        work.adaptive_checks += solver.take_checks();
        logged_solve(k, request);
        const double e = std::isnan(solver.gap()) ? 0. : solver.gap() * joint;
        if (solver.accepted_early()) {
            ++work.early_accepted;
            work.accepted_error += e;
            accepted_error_ += e;
        } else {
            work.residual_error += e;
        }
        r.iterations = solver.iterations();
        r.needed = solver.iterations();
        for (int s = 0; s < 2; ++s) {
            double total = 0.;
            for (std::int32_t t = 0; t < b.types[s]; ++t) total += request.range[s][t];
            r.last[s].resize(static_cast<std::size_t>(b.types[s]));
            for (std::int32_t t = 0; t < b.types[s]; ++t) r.last[s][static_cast<std::size_t>(t)] = total > 0. ? request.range[s][t] / total : 0.;
        }
        keep(solver.accepted_early() ? 1 : 0);
        note(b, solver.accepted_early() ? 1 : at_maximum(solver.gap(), tau), solver.gap(), tau, solver.iterations(), work);
        return solver;
    }

    void logged_solve(std::size_t k, const BoundaryRequest& request) {
        if (!cfg_.replay_log || !allow_provisional_) return;
        const BoundaryState& b = *request.state;
        current_solve_[k] = static_cast<std::int32_t>(solves_.size());
        solves_.push_back(ReplaySolve{static_cast<std::int32_t>(k), solvers_[k]->iterations(),
                                      {std::vector<double>(request.range[0], request.range[0] + b.types[0]),
                                       std::vector<double>(request.range[1], request.range[1] + b.types[1])}});
    }

    void note(const BoundaryState& b, std::int8_t kind, double gap, double tau, int iterations, Work& work) {
        if (!allow_provisional_) return;  // deployment solves are not logged
        if (kind >= 2 && kind <= 4 && std::isnan(gap)) kind = 5;
        if (kind == 2) ++work.max_satisfied;
        if (kind == 3) {
            ++work.max_exhausted;
            work.exhausted_gap_max = std::max(work.exhausted_gap_max, gap);
        }
        if (kind == 4) ++work.max_untested;
        log_.push_back(LogEntry{static_cast<std::int32_t>(round_), b.observation, iterations, kind, gap, tau});
    }
    // Classification of a fresh solve that was not accepted at a check.
    static std::int8_t at_maximum(double gap, double tau) noexcept { return tau > 0. ? (gap <= tau ? 2 : 3) : 4; }

    struct ReplaySolve {
        std::int32_t state, iterations;
        std::vector<double> range[2];
    };
    struct ReplayUpdate {
        std::int32_t round;
        std::int8_t seat;
        std::int32_t state, solve;
        std::vector<double> range;
    };

    SearchConfig cfg_;
    const Forest<R>* prefix_;
    std::vector<ReplaySolve> solves_;
    std::vector<ReplayUpdate> updates_;
    std::vector<std::int32_t> current_solve_;
    std::vector<std::uint8_t> accumulate_;
    std::size_t replay_scratch_bytes_ = 0;
    std::vector<LogEntry> log_;
    std::vector<Record> records_;
    std::vector<Commitment> commitments_;
    std::vector<double> commit_scratch_;
    std::vector<Neural> neural_;
    NeuralProvider provider_, observer_;
    std::size_t neural_peak_bytes_ = 0;
    std::vector<NeuralEntry> neural_log_;
    double accepted_error_ = 0.;
    std::int64_t round_ = 0;
    bool allow_provisional_ = true;
    const BoundaryState* base_;
    std::vector<std::unique_ptr<ContinuationSolver<R, M>>> solvers_;
    std::vector<Cache> cache_;
    Work setup_;
};

// ------------------------------------------------------------------------------------------------
// (4) External typed evaluator: values are written into the response buffers by the caller (Python, an
// offline LP oracle, or later a batched network) between `prepare` and `finish` of a seat update.
struct External {
    static constexpr bool history_resolved = false;
    template <class Forest>
    External(const Forest&, const double*, const SearchConfig&) {}
    void evaluate(std::span<const BoundaryRequest> batch, std::span<BoundaryResponse>, Work& work) { record_batch(batch, work); }
    std::size_t bytes() const noexcept { return 0; }
    Work setup() const noexcept { return {}; }
};

}  // namespace negamix::search
