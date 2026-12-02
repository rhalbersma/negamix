// SPDX-License-Identifier: BSL-1.0
// Balanced (or any-horizon) depth-limited recursive PDCFR+ over a prefix forest with a boundary evaluator.
//
// Optimizer: the #73 `apply_seat` with PDCFR+ (alpha 2.3, beta 0, gamma 5, damping 1), alternating seat
// updates within a round exactly as #67 RecursiveCFR.step and #73 Procedural::round: seat 0 is backed up
// and updated under the current profile, then seat 1 under the profile with seat 0's update applied. The
// boundary is evaluated inside each seat update with the profile frozen at that moment (the half-round's
// frozen profile): both seats' boundary ranges are read from it. Initial state: current = blueprint on the
// active (prefix) rows, zero regrets, averages and innovations. Each row carries its own optimizer clock
// (rt = at = clock); a fresh problem has one clock equal to the round count; rows carried across a horizon
// change keep theirs (#67 provenance rule), so rows are updated in groups of equal clock.
//
// Deployment (`stitch`): the prefix rows take the normalized realization average (or the current policy),
// rows below the horizon keep the blueprint, and a deploying evaluator (the equilibrium boundary) replaces
// the continuation rows by a solve at the ranges induced by the deployed prefix policy.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "evaluators.hpp"

namespace negamix::search {

// cold / policy / compatible: #67's rules. `all` and `average` are heuristic transfers to a changed problem:
// `all` carries regret, average, innovation and clock of every previously active row, including rows whose
// continuation payoffs changed. `average` keeps the previous deployed complete-strategy average instead: every
// newly active row gets the previous average numerator (prefix average, or the continuation accumulator for
// rows that were below the previous horizon) with its clock (the previous round count for continuation rows),
// its current policy from the previous current (prefix) or deployed continuation (below the horizon), and zero
// regret and innovation. Neither has a convergence guarantee; both are reported as heuristic.
enum class Reuse { cold, policy, compatible, all, average };

template <GameRules R, bool M, RangeEvaluator E>
class Solver {
public:
    using Game = ImplicitGame<R>;
    using Evaluator = E;
    static constexpr bool materialized = M;

    Solver(const Game& game, Horizon horizon, std::vector<double> blueprint, SearchConfig cfg = {})
        : game_(&game), blueprint_(std::move(blueprint)), cfg_(cfg), forest_(Forest<R>::prefix(game, std::move(horizon))),
          backup_(forest_), evaluator_(forest_, blueprint_.data(), cfg_), table_(forest_.rows(), w()) {
        if (blueprint_.size() != game.rows() * w()) throw std::invalid_argument("blueprint must have shape (rows, width)");
        const auto view = table_.view();
        for (std::size_t i = 0; i < forest_.rows(); ++i)
            std::copy_n(blueprint_.data() + global(i) * w(), w(), view.current + i * w());
        clock_.assign(forest_.rows(), 0);
        filtered_.resize(forest_.rows());
        distinct_.reserve(forest_.rows());
        q_.resize(forest_.rows() * w());
        weighted_.resize(forest_.rows() * w());
        policy_.resize(forest_.rows() * w());
        own_.resize(forest_.rows());
        leaf_.resize(forest_.leaves());
        history_.resize(forest_.leaves());
        const auto& boundary = forest_.boundary();
        std::size_t types[2] = {0, 0};
        for (const auto& b : boundary)
            for (int s = 0; s < 2; ++s) {
                offset_[s].push_back(types[s]);
                types[s] += static_cast<std::size_t>(b.types[s]);
            }
        for (int s = 0; s < 2; ++s) {
            range_[s].resize(types[s]);
            mass_[s].resize(types[s]);
            values_[s].resize(types[s]);
        }
        requests_.resize(boundary.size());
        responses_.resize(boundary.size());
        for (std::size_t b = 0; b < boundary.size(); ++b) {
            for (int s = 0; s < 2; ++s) {
                requests_[b].range[s] = range_[s].data() + offset_[s][b];
                requests_[b].mass[s] = mass_[s].data() + offset_[s][b];
                responses_[b].values[s] = values_[s].data() + offset_[s][b];
            }
            requests_[b].state = &boundary[b];
            responses_[b].history = history_.data() + boundary[b].offset;
        }
        for (const auto s : forest_.seats()) rows_[static_cast<std::size_t>(s)] += 1;
        work_.setup_histories = forest_.setup_visits();
        if constexpr (M) work_.setup_histories += backup_.histories();
        work_.absorb(evaluator_.setup());
    }
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;

    // ---------------------------------------------------------------- rounds
    void begin_round() noexcept {
        ++rounds_;
        for (auto& c : clock_) ++c;
    }

    // Compute own reach, both seats' boundary ranges and masses under local policy p; returns the batch.
    std::span<const BoundaryRequest> prepare(const double* p, int seat) noexcept {
        own_reach(forest_.parents(), p, w(), own_.data());
        const auto& boundary = forest_.boundary();
        for (std::size_t b = 0; b < boundary.size(); ++b) {
            const BoundaryState& st = boundary[b];
            for (int s = 0; s < 2; ++s) {
                double* r = range_[s].data() + offset_[s][b];
                for (std::int32_t t = 0; t < st.types[s]; ++t) {
                    const Sequence q = st.sequence[s][static_cast<std::size_t>(t)];
                    r[t] = q.info < 0 ? 1. : own_[static_cast<std::size_t>(q.info)] *
                                                 p[static_cast<std::size_t>(q.info) * w() + static_cast<std::size_t>(q.action)];
                }
            }
            for (int s = 0; s < 2; ++s) {
                double* m = mass_[s].data() + offset_[s][b];
                const double* other = range_[1 - s].data() + offset_[1 - s][b];
                std::fill_n(m, st.types[s], 0.);
                for (std::size_t h = 0; h < st.histories(); ++h)
                    m[st.history_type[s][h]] += st.chance[h] * other[st.history_type[1 - s][h]];
            }
            requests_[b].seat = seat;
        }
        return requests_;
    }

    std::span<BoundaryResponse> responses() noexcept { return responses_; }

    // Leaf values for seat's traversal from the evaluator's responses.
    void leaves(int seat) noexcept {
        if constexpr (E::history_resolved) {
            std::copy(history_.begin(), history_.end(), leaf_.begin());
        } else {
            const auto& boundary = forest_.boundary();
            for (std::size_t b = 0; b < boundary.size(); ++b) {
                const BoundaryState& st = boundary[b];
                const double* v = values_[seat].data() + offset_[seat][b];
                const double* m = mass_[seat].data() + offset_[seat][b];
                for (std::size_t h = 0; h < st.histories(); ++h) {
                    const auto t = static_cast<std::size_t>(st.history_type[seat][h]);
                    leaf_[st.offset + h] = static_cast<double>(1 - 2 * seat) * (m[t] > 0. ? v[t] : 0.);
                }
            }
        }
    }

    // Seat update after the evaluator filled the responses (prepare was called with the current policy).
    double finish(int seat) noexcept {
        const auto view = table_.view();
        leaves(seat);
        const std::uint64_t before = backup_.visits();
        const double root = backup_.seat_values(view.current, seat, leaf_.data(), nullptr, q_.data());
        work_.histories += backup_.visits() - before;
        realization_weights(view.current, own_.data(), forest_.rows(), w(), weighted_.data());
        update(seat);
        ++work_.seat_updates;
        work_.rows_updated += rows_[static_cast<std::size_t>(seat)];
        return root;
    }

    double seat_update(int seat) {
        const auto batch = prepare(table_.view().current, seat);
        if constexpr (requires { evaluator_.set_round(rounds_); }) evaluator_.set_round(rounds_);
        if (!batch.empty()) {
            evaluator_.evaluate(batch, responses_, work_);
            if constexpr (requires { evaluator_.accumulate(batch, seat, rounds_); }) evaluator_.accumulate(batch, seat, rounds_);
        }
        return finish(seat);
    }

    void round() {
        begin_round();
        seat_update(0);
        seat_update(1);
    }

    void advance(std::int64_t n) {
        for (std::int64_t k = 0; k < n; ++k) round();
    }

    // Seat-i counterfactual values under local policy p with the boundary evaluated at p (no update).
    double seat_backup(const double* p, int seat, double* q) {
        const auto batch = prepare(p, seat);
        if (!batch.empty()) evaluator_.evaluate(batch, responses_, work_);
        leaves(seat);
        return backup_.seat_values(p, seat, leaf_.data(), nullptr, q);
    }

    // ---------------------------------------------------------------- deployment
    // Complete global profile: prefix average (normalized, uniform where unobserved) or current policy,
    // blueprint below the horizon, and the evaluator's continuation where it deploys one.
    void stitch(bool average, double* out) {
        stitch_prefix(average, out);
        if constexpr (DeployingEvaluator<E>) {
            const auto batch = prepare(policy_.data(), -1);
            if (!batch.empty()) evaluator_.deploy(batch, out, deploy_);
        }
    }

    // Prefix policy (average or current) with the blueprint below the horizon; leaves it in policy_.
    void stitch_prefix(bool average, double* out) {
        std::copy(blueprint_.begin(), blueprint_.end(), out);
        const auto view = table_.view();
        if (average) normalize_policy(view.average, policy_.data(), forest_.counts().data(), forest_.rows(), w());
        else std::copy_n(view.current, forest_.rows() * w(), policy_.data());
        for (std::size_t i = 0; i < forest_.rows(); ++i) std::copy_n(policy_.data() + i * w(), w(), out + global(i) * w());
    }

    // CFR-D deployment: prefix realization average with the realization-weighted average of the continuation
    // solutions used in each seat's own updates (instead of a re-solve at the deployed prefix ranges).
    bool stitch_accumulated(double* out) {
        if constexpr (requires { evaluator_.deploy_accumulated(out); }) {
            stitch_prefix(true, out);
            evaluator_.deploy_accumulated(out);
            return true;
        } else {
            return false;
        }
    }

    // S5a: the complete-strategy average with the continuation recomputed from the replay log.
    bool stitch_replay(double* out) {
        if constexpr (requires { evaluator_.replay_deploy(out, deploy_); }) {
            stitch_prefix(true, out);
            evaluator_.replay_deploy(out, replay_);
            return true;
        } else {
            return false;
        }
    }

    // ---------------------------------------------------------------- state and provenance
    // Global layout: inactive rows hold the blueprint policy, zero regrets/averages/innovations, clock 0.
    void export_state(double* current, double* regret, double* average, double* innovation, std::int64_t* clock) const {
        const std::size_t n = game_->rows() * w();
        std::copy(blueprint_.begin(), blueprint_.end(), current);
        std::fill(regret, regret + n, 0.);
        std::fill(average, average + n, 0.);
        std::fill(innovation, innovation + n, 0.);
        std::fill(clock, clock + game_->rows(), 0);
        auto view = const_cast<StrategicTable&>(table_).view();
        for (std::size_t i = 0; i < forest_.rows(); ++i) {
            const std::size_t g = global(i) * w(), l = i * w();
            std::copy_n(view.current + l, w(), current + g);
            std::copy_n(view.regret + l, w(), regret + g);
            std::copy_n(view.average + l, w(), average + g);
            std::copy_n(view.innovation + l, w(), innovation + g);
            clock[global(i)] = clock_[i];
        }
    }

    // Exact continuation of the same optimization problem (resume): all four arrays, clocks and rounds.
    void import_state(const double* current, const double* regret, const double* average, const double* innovation,
                      const std::int64_t* clock, std::int64_t rounds) {
        const auto view = table_.view();
        for (std::size_t i = 0; i < forest_.rows(); ++i) {
            const std::size_t g = global(i) * w(), l = i * w();
            std::copy_n(current + g, w(), view.current + l);
            std::copy_n(regret + g, w(), view.regret + l);
            std::copy_n(average + g, w(), view.average + l);
            std::copy_n(innovation + g, w(), view.innovation + l);
            clock_[i] = clock[global(i)];
        }
        rounds_ = rounds;
    }

    // Horizon change (#67 RecursiveCFR.deepen): `cold` keeps the blueprint; `policy` copies the previous
    // current policy of every previously active row; `compatible` additionally carries regret, average,
    // innovation and clock of rows whose continuation lay entirely inside the previous horizon for every
    // occurrence (the previous problem's active & ~changed rows). Rows exposed to changed payoffs start
    // from zero memory. Returns the carried rows (global indices).
    template <class Old>
    std::vector<std::int32_t> transfer_from(const Old& old, Reuse mode) {
        if (&old.game() != game_) throw std::invalid_argument("transfer between different games");
        const std::size_t n = game_->rows() * w();
        std::vector<double> x(n), y(n), z(n), u(n);
        std::vector<std::int64_t> clock(game_->rows());
        old.export_state(x.data(), y.data(), z.data(), u.data(), clock.data());
        std::vector<std::uint8_t> active(game_->rows(), 0), compatible(game_->rows(), 0);
        for (std::size_t j = 0; j < old.forest().rows(); ++j) {
            const auto g = static_cast<std::size_t>(old.forest().global_of()[j]);
            active[g] = 1;
            compatible[g] = old.forest().changed()[j] == 0;
        }
        std::vector<double> cont(n, 0.);
        std::vector<std::uint8_t> mask(game_->rows(), 0);
        old.continuation_average(cont.data(), mask.data());
        return transfer_global(x.data(), y.data(), z.data(), u.data(), clock.data(), active.data(), compatible.data(), mode,
                               cont.data(), mask.data(), old.rounds());
    }

    // Continuation-average numerators below the horizon (global layout) and their row mask; none for
    // evaluators without an accumulator.
    void continuation_average(double* global, std::uint8_t* mask) const {
        if constexpr (requires { evaluator_.accumulated_global(global, mask); }) evaluator_.accumulated_global(global, mask);
    }

    // ---------------------------------------------------------------- checkpoints
    // Evaluator state (continuation accumulators, last solves, reuse cache) and work counters. Together with
    // export_state / import_state this is the complete state: resuming is bitwise identical to an
    // uninterrupted run, including stitched profiles and work counts.
    std::vector<double> evaluator_state() const {
        if constexpr (requires { evaluator_.save(); }) return evaluator_.save();
        else return {};
    }
    void set_evaluator_state(const double* data, std::size_t size) {
        if constexpr (requires { evaluator_.load(data, size); }) evaluator_.load(data, size);
        else if (size != 0) throw std::invalid_argument("this evaluator has no checkpoint state");
    }
    std::vector<double> work_state() const {
        auto a = save_work(work_), b = save_work(deploy_);
        a.insert(a.end(), b.begin(), b.end());
        return a;
    }
    void set_work_state(const double* data, std::size_t size) {
        if (size != 2 * work_size) throw std::invalid_argument("work checkpoint has the wrong size");
        work_ = load_work(data);
        deploy_ = load_work(data + work_size);
    }

    // The same from a previous problem's exported global state and its active and compatible row masks.
    std::vector<std::int32_t> transfer_global(const double* current, const double* regret, const double* average,
                                              const double* innovation, const std::int64_t* clock,
                                              const std::uint8_t* active, const std::uint8_t* compatible, Reuse mode,
                                              const double* continuation = nullptr,
                                              const std::uint8_t* continuation_mask = nullptr,
                                              std::int64_t previous_rounds = 0) {
        for (std::size_t g = 0; g < game_->rows(); ++g)
            if (active[g] && forest_.local_of()[g] < 0)
                throw std::invalid_argument("new horizon does not extend the previous prefix");
        std::vector<std::int32_t> carried;
        if (mode == Reuse::cold) return carried;
        const auto nv = table_.view();
        if (mode == Reuse::average) {
            std::vector<double> deployed(w());
            for (std::size_t i = 0; i < forest_.rows(); ++i) {
                const auto g = global(i);
                if (active[g]) {
                    std::copy_n(current + g * w(), w(), nv.current + i * w());
                    std::copy_n(average + g * w(), w(), nv.average + i * w());
                    clock_[i] = clock[g];
                } else if (continuation_mask && continuation_mask[g]) {
                    normalize_policy(continuation + g * w(), deployed.data(), forest_.counts().data() + i, 1, w());
                    std::copy_n(deployed.data(), w(), nv.current + i * w());
                    std::copy_n(continuation + g * w(), w(), nv.average + i * w());
                    clock_[i] = previous_rounds;
                } else {
                    continue;
                }
                carried.push_back(static_cast<std::int32_t>(g));
            }
            return carried;
        }
        for (std::size_t g = 0; g < game_->rows(); ++g) {
            if (!active[g]) continue;
            const auto i = static_cast<std::size_t>(forest_.local_of()[g]);
            std::copy_n(current + g * w(), w(), nv.current + i * w());
            if ((mode == Reuse::compatible && compatible[g]) || mode == Reuse::all) {
                std::copy_n(regret + g * w(), w(), nv.regret + i * w());
                std::copy_n(average + g * w(), w(), nv.average + i * w());
                std::copy_n(innovation + g * w(), w(), nv.innovation + i * w());
                clock_[i] = clock[g];
                carried.push_back(static_cast<std::int32_t>(g));
            }
        }
        return carried;
    }

    // ---------------------------------------------------------------- accessors
    const Game& game() const noexcept { return *game_; }
    const Forest<R>& forest() const noexcept { return forest_; }
    const StrategicTable& table() const noexcept { return table_; }
    StrategicTable& table() noexcept { return table_; }
    const std::vector<std::int64_t>& clocks() const noexcept { return clock_; }
    std::int64_t rounds() const noexcept { return rounds_; }
    E& evaluator() noexcept { return evaluator_; }
    const Work& work() const noexcept { return work_; }
    Work& mutable_work() noexcept { return work_; }
    const Work& deploy_work() const noexcept { return deploy_; }
    const Work& replay_work() const noexcept { return replay_; }
    const std::vector<double>& blueprint() const noexcept { return blueprint_; }
    std::span<const double> ranges(int s) const noexcept { return range_[s]; }
    std::span<const double> masses(int s) const noexcept { return mass_[s]; }
    std::span<const double> values(int s) const noexcept { return values_[s]; }
    std::span<const double> leaf_values() const noexcept { return leaf_; }
    std::size_t type_offset(int s, std::size_t b) const noexcept { return offset_[s][b]; }

    struct Memory {
        std::size_t topology, strategic, working, evaluator_topology, evaluator_strategic, evaluator_working;
        std::size_t continuation_average;  // ORACLE: materialized continuation average (part of evaluator_strategic)
        std::size_t blueprint;             // blueprint array (rows x width); implicit, i.e. 0, when uniform
        std::size_t replay_log;            // S5a replay log (persistent when replay deployment is used)
    };
    // Bytes: topology = implicit game representation + prefix forest tables (+ prefix history arrays when
    // materialized); strategic = the prefix optimizer state (four arrays) and clocks; blueprint = the stored
    // blueprint (needed only below the horizon of a fixed-profile boundary, and implicit when uniform); working =
    // traversal and boundary buffers. Evaluator bytes are split the same way.
    Memory memory() const noexcept {
        Memory m{};
        m.topology = game_->representation_bytes() + forest_.bytes() + backup_.topology_bytes();
        m.strategic = table_.bytes() + clock_.size() * sizeof(std::int64_t);
        m.blueprint = blueprint_.size() * sizeof(double);
        m.working = backup_.scratch_bytes() +
                    (q_.capacity() + weighted_.capacity() + policy_.capacity() + own_.capacity() + leaf_.capacity() +
                     history_.capacity()) * sizeof(double) +
                    filtered_.capacity() * sizeof(std::int64_t) + distinct_.capacity() * sizeof(std::int64_t);
        for (int s = 0; s < 2; ++s) m.working += (range_[s].capacity() + mass_[s].capacity() + values_[s].capacity()) * sizeof(double);
        if constexpr (requires { evaluator_.topology_bytes(); }) {
            m.evaluator_topology = evaluator_.topology_bytes();
            m.evaluator_strategic = evaluator_.strategic_bytes();
            m.evaluator_working = evaluator_.scratch_bytes();
            m.continuation_average = evaluator_.continuation_average_bytes();
            if constexpr (requires { evaluator_.replay_log_bytes(); }) m.replay_log = evaluator_.replay_log_bytes();
        } else {
            m.evaluator_topology = evaluator_.bytes();
        }
        return m;
    }

private:
    std::size_t w() const noexcept { return static_cast<std::size_t>(game_->width()); }
    std::size_t global(std::size_t i) const noexcept { return static_cast<std::size_t>(forest_.global_of()[i]); }

    void update(int seat) noexcept {
        const auto view = table_.view();
        const auto& seats = forest_.seats();
        distinct_.clear();
        for (std::size_t i = 0; i < clock_.size(); ++i)
            if (seats[i] == seat && std::find(distinct_.begin(), distinct_.end(), clock_[i]) == distinct_.end())
                distinct_.push_back(clock_[i]);
        std::sort(distinct_.begin(), distinct_.end());
        if (distinct_.size() == 1) {
            apply_seat(view, q_.data(), weighted_.data(), forest_.counts(), seats, seat, schedule_, distinct_[0], distinct_[0]);
            return;
        }
        for (const auto t : distinct_) {
            for (std::size_t i = 0; i < clock_.size(); ++i) filtered_[i] = clock_[i] == t ? seats[i] : -1;
            apply_seat(view, q_.data(), weighted_.data(), forest_.counts(), filtered_, seat, schedule_, t, t);
        }
    }

    const Game* game_;
    std::vector<double> blueprint_;
    SearchConfig cfg_;
    Forest<R> forest_;
    Backup<R, M> backup_;
    E evaluator_;
    StrategicTable table_;
    PredictiveDcfrPlus schedule_{2.3, 0., 5};
    std::vector<std::int64_t> clock_, filtered_, distinct_;
    std::vector<double> q_, weighted_, policy_, own_, leaf_, history_;
    std::vector<double> range_[2], mass_[2], values_[2];
    std::vector<std::size_t> offset_[2];
    std::vector<BoundaryRequest> requests_;
    std::vector<BoundaryResponse> responses_;
    std::uint64_t rows_[2] = {0, 0};
    std::int64_t rounds_ = 0;
    Work work_, deploy_, replay_;
};

}  // namespace negamix::search
