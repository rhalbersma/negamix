// SPDX-License-Identifier: BSL-1.0
// pybind11 module `negamix_search`: the native depth-limited recursive search for the Python harness.
// Runtime selection (game, topology, boundary) happens once at construction; the boundary below it is a
// small virtual interface over statically typed solvers, called once per batch of rounds. Arrays cross as
// contiguous float64 NumPy arrays in the global (Python) row order; the GIL is released in native loops.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <variant>

#include "negamix/negamix.hpp"
#include "negamix/search/search.hpp"

namespace py = pybind11;
using namespace negamix;
using namespace negamix::search;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Int64 = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

template <class T>
py::array_t<T> numpy(const T* data, std::vector<py::ssize_t> shape) {
    py::array_t<T> out(shape);
    std::size_t n = 1;
    for (auto s : shape) n *= static_cast<std::size_t>(s);
    std::copy_n(data, n, out.mutable_data());
    return out;
}

// ------------------------------------------------------------------------------------------------ games
template <GameRules R>
struct GameData {
    using Rules = R;
    explicit GameData(R rules) : game(std::move(rules)), arrays(game), depths(observation_depths(game)) {}
    ImplicitGame<R> game;
    Materialized<R> arrays;  // exact best responses of complete profiles
    std::vector<int> depths;
    std::mutex lock;
};

using AnyGame = std::variant<std::shared_ptr<GameData<games::Kuhn>>, std::shared_ptr<GameData<games::Leduc>>,
                             std::shared_ptr<GameData<games::LD6>>, std::shared_ptr<GameData<ThreeType>>>;

AnyGame game_named(const std::string& name) {
    static std::map<std::string, AnyGame> cache;
    static std::mutex m;
    std::lock_guard guard(m);
    if (auto it = cache.find(name); it != cache.end()) return it->second;
    AnyGame g;
    if (name == "kuhn") g = std::make_shared<GameData<games::Kuhn>>(games::Kuhn(3));
    else if (name == "kuhn13") g = std::make_shared<GameData<games::Kuhn>>(games::Kuhn(13));
    else if (name == "leduc") g = std::make_shared<GameData<games::Leduc>>(games::Leduc());
    else if (name == "ld6") g = std::make_shared<GameData<games::LD6>>(games::LD6());
    else if (name == "three-type") g = std::make_shared<GameData<ThreeType>>(ThreeType());
    else throw std::invalid_argument("unknown search game " + name);
    cache.emplace(name, g);
    return g;
}

template <GameRules R>
Horizon parse_horizon(const ImplicitGame<R>& game, const py::object& spec) {
    if (py::isinstance<py::str>(spec)) {
        const auto s = spec.cast<std::string>();
        if (s == "full") return full_horizon();
        if (s == "round") {
            if constexpr (std::is_same_v<R, games::Leduc>)
                return predicate_horizon(game, [](const games::Leduc::State& st, int) { return st.round == 1; }, "round");
            else throw std::invalid_argument("the round horizon is only defined in Leduc");
        }
        if (s.size() > 1 && s[0] == 'd') return balanced_horizon(game, std::stoi(s.substr(1)));
        throw std::invalid_argument("horizon must be 'full', 'round', 'd<k>' or a list of cut observations");
    }
    auto cut = spec.cast<std::vector<std::int32_t>>();
    return explicit_horizon(static_cast<std::size_t>(game.observations()), cut, "explicit");
}

template <GameRules R>
const double* checked(const ImplicitGame<R>& game, const Array& p, const char* what) {
    if (p.ndim() != 2 || static_cast<std::size_t>(p.shape(0)) != game.rows() ||
        static_cast<std::size_t>(p.shape(1)) != static_cast<std::size_t>(game.width()))
        throw std::invalid_argument(std::string(what) + " must have shape (rows, width)");
    return p.data();
}

py::dict work_dict(const Work& w) {
    py::dict d;
    d["histories"] = w.histories;
    d["setup_histories"] = w.setup_histories;
    d["rows_updated"] = w.rows_updated;
    d["seat_updates"] = w.seat_updates;
    d["boundary_calls"] = w.boundary_calls;
    d["boundary_requests"] = w.boundary_requests;
    d["boundary_histories"] = w.boundary_histories;
    d["boundary_max_batch"] = w.boundary_max_batch;
    d["cache_hits"] = w.cache_hits;
    d["continuation_histories"] = w.continuation_histories;
    d["nested_solves"] = w.nested_solves;
    d["nested_iterations"] = w.nested_iterations;
    d["nested_histories"] = w.nested_histories;
    d["nested_rows_updated"] = w.nested_rows_updated;
    d["nested_unreached"] = w.nested_unreached;
    d["provisional_evaluations"] = w.provisional_evaluations;
    d["provisional_accepted"] = w.provisional_accepted;
    d["provisional_histories"] = w.provisional_histories;
    d["provisional_wasted"] = w.provisional_wasted;
    d["adaptive_checks"] = w.adaptive_checks;
    d["early_accepted"] = w.early_accepted;
    d["tremble_checks"] = w.tremble_checks;
    d["tremble_rejections"] = w.tremble_rejections;
    d["max_satisfied"] = w.max_satisfied;
    d["max_exhausted"] = w.max_exhausted;
    d["max_untested"] = w.max_untested;
    d["exhausted_gap_max"] = w.exhausted_gap_max;
    d["accepted_error"] = w.accepted_error;
    d["residual_error"] = w.residual_error;
    d["nested_gap_max"] = w.nested_gap_max;
    d["nested_gap_mean"] = w.nested_solves > w.nested_unreached
                               ? w.nested_gap_sum / static_cast<double>(w.nested_solves - w.nested_unreached)
                               : 0.;
    d["nested_gap_last"] = w.nested_gap_last;
    d["neural_calls"] = w.neural_calls;
    d["neural_queries"] = w.neural_queries;
    d["neural_batch_max"] = w.neural_batch_max;
    d["neural_candidates"] = w.neural_candidates;
    d["neural_accepted"] = w.neural_accepted;
    d["neural_value_rejections"] = w.neural_value_rejections;
    d["neural_values_used"] = w.neural_values_used;
    return d;
}

// ------------------------------------------------------------------------------------------------ search
struct AnySearch {
    virtual ~AnySearch() = default;
    virtual void advance(std::int64_t n) = 0;
    virtual void begin_round() = 0;
    virtual py::list prepare(int seat) = 0;
    virtual double finish(int seat, const py::list& values) = 0;
    virtual py::tuple seat_backup(const Array& p, int seat) = 0;
    virtual Array stitch(bool average) = 0;
    virtual py::object stitch_accumulated() = 0;
    virtual py::dict state() = 0;
    virtual void set_state(const Array&, const Array&, const Array&, const Array&, const Int64&, std::int64_t,
                           const std::optional<Array>&, const std::optional<Array>&) = 0;
    virtual py::array_t<std::int32_t> transfer(AnySearch& old, const std::string& mode) = 0;
    virtual py::dict work() = 0;
    virtual py::dict deploy_work() = 0;
    virtual py::dict memory() = 0;
    virtual py::dict info() = 0;
    virtual std::int64_t rounds() = 0;
    virtual const void* game_id() = 0;
    virtual py::list boundary_values(const Array& p, int seat) = 0;
    virtual py::list last_evaluations() = 0;
    virtual py::dict evaluation_log() = 0;
    virtual py::object stitch_replay() = 0;
    virtual py::dict replay_info() = 0;
    virtual void set_accumulation(const std::vector<std::uint8_t>& mask) = 0;
    virtual py::list commitments() = 0;
    virtual void set_neural(py::object fn) = 0;
    virtual void set_observer(py::object fn) = 0;
    virtual py::list continuation_rows() = 0;
    virtual std::size_t neural_peak_bytes() = 0;
    virtual py::dict neural_log() = 0;
};

template <GameRules R, bool M, class E>
struct SearchImpl final : AnySearch {
    SearchImpl(std::shared_ptr<GameData<R>> g, Horizon h, std::vector<double> blueprint, SearchConfig cfg)
        : data(std::move(g)), solver(data->game, std::move(h), std::move(blueprint), cfg) {}
    std::shared_ptr<GameData<R>> data;
    Solver<R, M, E> solver;

    std::size_t w() const { return static_cast<std::size_t>(data->game.width()); }
    std::size_t n() const { return data->game.rows(); }

    std::vector<double> local(const double* global) const {
        const auto& f = solver.forest();
        std::vector<double> out(f.rows() * w());
        for (std::size_t i = 0; i < f.rows(); ++i)
            std::copy_n(global + static_cast<std::size_t>(f.global_of()[i]) * w(), w(), out.data() + i * w());
        return out;
    }

    void advance(std::int64_t k) override {
        if constexpr (std::is_same_v<E, External>) throw std::logic_error("external boundaries are driven by prepare/finish");
        else {
            py::gil_scoped_release release;
            solver.advance(k);
        }
    }
    void begin_round() override { solver.begin_round(); }

    py::list prepare(int seat) override {
        const auto batch = solver.prepare(solver.table().view().current, seat);
        if (!batch.empty()) solver.evaluator().evaluate(batch, solver.responses(), solver.mutable_work());
        py::list out;
        for (const auto& r : batch) {
            py::dict d;
            const auto& b = *r.state;
            d["observation"] = b.observation;
            for (int s = 0; s < 2; ++s) {
                d[s == 0 ? "range0" : "range1"] = numpy(r.range[s], {b.types[s]});
                d[s == 0 ? "mass0" : "mass1"] = numpy(r.mass[s], {b.types[s]});
            }
            out.append(d);
        }
        return out;
    }

    double finish(int seat, const py::list& values) override {
        auto responses = solver.responses();
        if (values.size() != responses.size()) throw std::invalid_argument("one value pair per boundary state");
        const auto& boundary = solver.forest().boundary();
        for (std::size_t b = 0; b < responses.size(); ++b) {
            auto pair = values[b].cast<py::tuple>();
            for (int s = 0; s < 2; ++s) {
                auto v = pair[static_cast<std::size_t>(s)].cast<Array>();
                if (v.size() != boundary[b].types[s]) throw std::invalid_argument("value vector has the wrong size");
                std::copy_n(v.data(), v.size(), responses[b].values[s]);
            }
        }
        return solver.finish(seat);
    }

    py::tuple seat_backup(const Array& p, int seat) override {
        const auto pl = local(checked(data->game, p, "policy"));
        std::vector<double> q(pl.size());
        double root;
        {
            py::gil_scoped_release release;
            root = solver.seat_backup(pl.data(), seat, q.data());
        }
        Array out({n(), w()});
        std::fill_n(out.mutable_data(), n() * w(), 0.);
        const auto& f = solver.forest();
        for (std::size_t i = 0; i < f.rows(); ++i)
            std::copy_n(q.data() + i * w(), w(), out.mutable_data() + static_cast<std::size_t>(f.global_of()[i]) * w());
        return py::make_tuple(root, out);
    }

    Array stitch(bool average) override {
        Array out({n(), w()});
        py::gil_scoped_release release;
        solver.stitch(average, out.mutable_data());
        return out;
    }

    py::object stitch_accumulated() override {
        Array out({n(), w()});
        bool ok;
        {
            py::gil_scoped_release release;
            ok = solver.stitch_accumulated(out.mutable_data());
        }
        return ok ? py::object(out) : py::object(py::none());
    }

    py::dict state() override {
        Array a({n(), w()}), b({n(), w()}), c({n(), w()}), d({n(), w()});
        Int64 clock(static_cast<py::ssize_t>(n()));
        solver.export_state(a.mutable_data(), b.mutable_data(), c.mutable_data(), d.mutable_data(), clock.mutable_data());
        py::dict out;
        out["current"] = a;
        out["regret"] = b;
        out["average"] = c;
        out["innovation"] = d;
        out["clock"] = clock;
        out["rounds"] = solver.rounds();
        const auto ev = solver.evaluator_state();
        const auto wk = solver.work_state();
        out["evaluator"] = numpy(ev.data(), {static_cast<py::ssize_t>(ev.size())});
        out["work"] = numpy(wk.data(), {static_cast<py::ssize_t>(wk.size())});
        Array cont({n(), w()});
        std::fill_n(cont.mutable_data(), n() * w(), 0.);
        std::vector<std::uint8_t> mask(n(), 0);
        solver.continuation_average(cont.mutable_data(), mask.data());
        py::array_t<bool> cm(static_cast<py::ssize_t>(n()));
        for (std::size_t g = 0; g < n(); ++g) cm.mutable_data()[g] = mask[g] != 0;
        out["continuation_average"] = cont;
        out["continuation_mask"] = cm;
        return out;
    }

    void set_state(const Array& a, const Array& b, const Array& c, const Array& d, const Int64& clock,
                   std::int64_t rounds, const std::optional<Array>& evaluator, const std::optional<Array>& work) override {
        const auto& g = data->game;
        if (static_cast<std::size_t>(clock.size()) != n()) throw std::invalid_argument("clock must have one entry per row");
        solver.import_state(checked(g, a, "current"), checked(g, b, "regret"), checked(g, c, "average"),
                            checked(g, d, "innovation"), clock.data(), rounds);
        if (evaluator) solver.set_evaluator_state(evaluator->data(), static_cast<std::size_t>(evaluator->size()));
        if (work) solver.set_work_state(work->data(), static_cast<std::size_t>(work->size()));
    }

    py::array_t<std::int32_t> transfer(AnySearch& old, const std::string& mode) override {
        if (old.game_id() != game_id()) throw std::invalid_argument("transfer between different games");
        Reuse reuse;
        if (mode == "cold") reuse = Reuse::cold;
        else if (mode == "policy") reuse = Reuse::policy;
        else if (mode == "compatible") reuse = Reuse::compatible;
        else if (mode == "all") reuse = Reuse::all;
        else if (mode == "average") reuse = Reuse::average;
        else throw std::invalid_argument("reuse must be cold, policy, compatible, all or average");
        py::dict st = old.state();
        py::dict inf = old.info();
        auto active = inf["active"].cast<py::array_t<bool>>();
        auto compatible = inf["compatible"].cast<py::array_t<bool>>();
        auto cmask = st["continuation_mask"].cast<py::array_t<bool>>();
        std::vector<std::uint8_t> am(n()), cm(n()), km(n());
        for (std::size_t g = 0; g < n(); ++g) {
            am[g] = active.data()[g];
            cm[g] = compatible.data()[g];
            km[g] = cmask.data()[g];
        }
        const auto carried = solver.transfer_global(
            st["current"].cast<Array>().data(), st["regret"].cast<Array>().data(), st["average"].cast<Array>().data(),
            st["innovation"].cast<Array>().data(), st["clock"].cast<Int64>().data(), am.data(), cm.data(), reuse,
            st["continuation_average"].cast<Array>().data(), km.data(), st["rounds"].cast<std::int64_t>());
        return numpy(carried.data(), {static_cast<py::ssize_t>(carried.size())});
    }

    py::dict work() override { return work_dict(solver.work()); }
    py::dict deploy_work() override { return work_dict(solver.deploy_work()); }

    py::dict memory() override {
        const auto m = solver.memory();
        py::dict d;
        d["topology"] = m.topology;
        d["strategic"] = m.strategic;
        d["working"] = m.working;
        d["evaluator_topology"] = m.evaluator_topology;
        d["evaluator_strategic"] = m.evaluator_strategic;
        d["evaluator_working"] = m.evaluator_working;
        d["continuation_average"] = m.continuation_average;
        d["blueprint"] = m.blueprint;
        d["replay_log"] = m.replay_log;
        d["game_representation"] = data->game.representation_bytes();
        return d;
    }

    py::dict info() override {
        const auto& f = solver.forest();
        py::array_t<bool> active(static_cast<py::ssize_t>(n())), compatible(static_cast<py::ssize_t>(n()));
        std::fill_n(active.mutable_data(), n(), false);
        std::fill_n(compatible.mutable_data(), n(), false);
        for (std::size_t i = 0; i < f.rows(); ++i) {
            const auto g = static_cast<std::size_t>(f.global_of()[i]);
            active.mutable_data()[g] = true;
            compatible.mutable_data()[g] = f.changed()[i] == 0;
        }
        py::list boundary;
        for (const auto& b : f.boundary()) {
            py::dict d;
            d["observation"] = b.observation;
            d["actor"] = b.actor;
            d["depth"] = b.depth;
            d["histories"] = b.histories();
            d["types"] = py::make_tuple(b.types[0], b.types[1]);
            d["channels0"] = b.channel_of_type[0];
            d["channels1"] = b.channel_of_type[1];
            d["chance"] = numpy(b.chance.data(), {static_cast<py::ssize_t>(b.histories())});
            d["type0"] = numpy(b.history_type[0].data(), {static_cast<py::ssize_t>(b.histories())});
            d["type1"] = numpy(b.history_type[1].data(), {static_cast<py::ssize_t>(b.histories())});
            boundary.append(d);
        }
        py::dict d;
        d["active"] = active;
        d["compatible"] = compatible;
        d["boundary"] = boundary;
        d["horizon"] = f.horizon().label;
        d["rows"] = f.rows();
        d["leaves"] = f.leaves();
        d["materialized"] = M;
        d["history_resolved"] = E::history_resolved;
        return d;
    }

    std::int64_t rounds() override { return solver.rounds(); }
    const void* game_id() override { return &data->game; }

    // The evaluations used by the last seat update (call before stitching): ranges, masses, values used and, for
    // adaptive nested boundaries, how each was obtained.
    py::list last_evaluations() override {
        py::list out;
        const auto& boundary = solver.forest().boundary();
        for (std::size_t b = 0; b < boundary.size(); ++b) {
            py::dict d;
            d["observation"] = boundary[b].observation;
            for (int s = 0; s < 2; ++s) {
                const auto o = solver.type_offset(s, b);
                const auto t = static_cast<py::ssize_t>(boundary[b].types[s]);
                d[s == 0 ? "range0" : "range1"] = numpy(solver.ranges(s).data() + o, {t});
                d[s == 0 ? "mass0" : "mass1"] = numpy(solver.masses(s).data() + o, {t});
                d[s == 0 ? "values0" : "values1"] = numpy(solver.values(s).data() + o, {t});
            }
            if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) {
                const auto& r = solver.evaluator().record(b);
                d["mode"] = r.mode;
                d["iterations"] = r.iterations;
                d["gap"] = r.gap;
                d["trembled"] = r.trembled;
                d["signal"] = r.signal;
                d["initial"] = r.initial;
                d["tried_reuse"] = r.tried_reuse;
                d["joint"] = r.joint;
                d["solution_gap"] = solver.evaluator().solver(b).gap();
            }
            out.append(d);
        }
        return out;
    }

    py::object stitch_replay() override {
        Array out({n(), w()});
        bool ok;
        {
            py::gil_scoped_release release;
            ok = solver.stitch_replay(out.mutable_data());
        }
        return ok ? py::object(out) : py::object(py::none());
    }

    // S5b: per boundary state, the running bound on the opponent's typed counterfactual values for each seat's
    // continuation (numerator and weight; empty before the first update).
    py::list commitments() override {
        py::list out;
        if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) {
            auto& e = solver.evaluator();
            for (std::size_t k = 0; k < e.size(); ++k) {
                const auto& c = e.commitment(k);
                py::dict d;
                for (int s = 0; s < 2; ++s) {
                    py::array_t<double> b(static_cast<py::ssize_t>(c.bound[s].size()));
                    std::copy(c.bound[s].begin(), c.bound[s].end(), b.mutable_data());
                    d[s == 0 ? "bound0" : "bound1"] = b;
                    d[s == 0 ? "weight0" : "weight1"] = c.weight[s];
                }
                out.append(d);
            }
        }
        return out;
    }

    // S6: the network provider. fn(queries) gets a list of dicts {state, observation, range0, range1} (one per boundary
    // state of the seat update) and returns, per query, (policy [local rows, width], values0 [types0], values1 [types1]).
    void set_neural(py::object fn) override {
        if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) {
            auto& e = solver.evaluator();
            if (fn.is_none()) {
                e.set_neural({});
                return;
            }
            const std::size_t width = w();
            e.set_neural([fn, &e, width](std::span<NeuralQuery> queries) {
                py::gil_scoped_acquire gil;
                py::list items;
                for (const auto& q : queries) {
                    const auto& st = e.solver(static_cast<std::size_t>(q.state)).state();
                    py::dict d;
                    d["state"] = q.state;
                    d["observation"] = st.observation;
                    for (int s = 0; s < 2; ++s) {
                        py::array_t<double> r(static_cast<py::ssize_t>(st.types[s]));
                        std::copy_n(q.range[s], st.types[s], r.mutable_data());
                        d[s == 0 ? "range0" : "range1"] = r;
                    }
                    items.append(d);
                }
                py::list results = fn(items);
                if (results.size() != queries.size()) throw std::invalid_argument("one result per neural query");
                for (std::size_t i = 0; i < queries.size(); ++i) {
                    auto& q = queries[i];
                    const auto& st = e.solver(static_cast<std::size_t>(q.state)).state();
                    const std::size_t rows = e.continuation_rows(static_cast<std::size_t>(q.state)).size();
                    py::tuple t = results[i].cast<py::tuple>();
                    auto policy = t[0].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
                    if (static_cast<std::size_t>(policy.size()) != rows * width) throw std::invalid_argument("policy shape");
                    std::copy_n(policy.data(), rows * width, q.policy);
                    for (int s = 0; s < 2; ++s) {
                        auto v = t[1 + s].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
                        if (v.size() != st.types[s]) throw std::invalid_argument("values shape");
                        std::copy_n(v.data(), st.types[s], q.values[s]);
                    }
                }
            });
        } else {
            throw std::logic_error("neural providers need the nested boundary");
        }
    }

    // S7a: observer fn(queries) with the same query dicts as set_neural; its return value is ignored.
    void set_observer(py::object fn) override {
        if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) {
            auto& e = solver.evaluator();
            if (fn.is_none()) {
                e.set_observer({});
                return;
            }
            const std::int64_t* rounds = nullptr;
            (void)rounds;
            e.set_observer([fn, &e](std::span<NeuralQuery> queries) {
                py::gil_scoped_acquire gil;
                py::list items;
                for (const auto& q : queries) {
                    const auto& st = e.solver(static_cast<std::size_t>(q.state)).state();
                    py::dict d;
                    d["state"] = q.state;
                    d["observation"] = st.observation;
                    for (int s = 0; s < 2; ++s) {
                        py::array_t<double> r(static_cast<py::ssize_t>(st.types[s]));
                        std::copy_n(q.range[s], st.types[s], r.mutable_data());
                        d[s == 0 ? "range0" : "range1"] = r;
                    }
                    items.append(d);
                }
                fn(items);
            });
        } else {
            throw std::logic_error("observers need the nested boundary");
        }
    }

    py::list continuation_rows() override {
        py::list out;
        if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) {
            auto& e = solver.evaluator();
            for (std::size_t k = 0; k < e.size(); ++k) {
                const auto& g = e.continuation_rows(k);
                py::array_t<std::int32_t> a(static_cast<py::ssize_t>(g.size()));
                std::copy(g.begin(), g.end(), a.mutable_data());
                out.append(a);
            }
        }
        return out;
    }

    py::dict neural_log() override {
        py::dict d;
        if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) {
            const auto& log = solver.evaluator().neural_log();
            const auto n = static_cast<py::ssize_t>(log.size());
            py::array_t<std::int32_t> round(n), obs(n);
            py::array_t<double> gap(n), disc(n), joint(n);
            py::array_t<std::int8_t> ok(n);
            for (py::ssize_t i = 0; i < n; ++i) {
                const auto& e = log[static_cast<std::size_t>(i)];
                round.mutable_data()[i] = e.round;
                obs.mutable_data()[i] = e.observation;
                gap.mutable_data()[i] = e.gap;
                disc.mutable_data()[i] = e.discrepancy;
                joint.mutable_data()[i] = e.joint;
                ok.mutable_data()[i] = e.accepted;
            }
            d["round"] = round;
            d["observation"] = obs;
            d["gap"] = gap;
            d["discrepancy"] = disc;
            d["joint"] = joint;
            d["accepted"] = ok;
        }
        return d;
    }

    std::size_t neural_peak_bytes() override {
        if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) return solver.evaluator().neural_peak_bytes();
        return 0;
    }

    py::dict replay_info() override {
        py::dict d;
        if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) {
            auto& e = solver.evaluator();
            d["log_bytes"] = e.replay_log_bytes();
            d["solves"] = e.replay_solves();
            d["updates"] = e.replay_updates();
            d["scratch_bytes"] = e.replay_scratch_bytes();
            d["accumulated_allocated_bytes"] = e.accumulated_allocated_bytes();
            d["oracle_bytes"] = e.continuation_average_bytes();
            d["commitment_bytes"] = e.commitment_bytes();
            d["work"] = work_dict(solver.replay_work());
        }
        return d;
    }

    void set_accumulation(const std::vector<std::uint8_t>& mask) override {
        if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) solver.evaluator().set_accumulation(mask);
        else throw std::logic_error("accumulation masks need a nested boundary");
    }

    // S5-0: per evaluation used by a seat update, its round, observation, kind, gap, tolerance and iterations.
    py::dict evaluation_log() override {
        py::dict d;
        if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>) {
            const auto& log = solver.evaluator().log();
            const auto n = static_cast<py::ssize_t>(log.size());
            py::array_t<std::int32_t> round(n), observation(n), iterations(n);
            py::array_t<std::int8_t> kind(n);
            Array gap(n), tolerance(n);
            for (py::ssize_t i = 0; i < n; ++i) {
                const auto& e = log[static_cast<std::size_t>(i)];
                round.mutable_data()[i] = e.round;
                observation.mutable_data()[i] = e.observation;
                iterations.mutable_data()[i] = e.iterations;
                kind.mutable_data()[i] = e.kind;
                gap.mutable_data()[i] = e.gap;
                tolerance.mutable_data()[i] = e.tolerance;
            }
            d["round"] = round;
            d["observation"] = observation;
            d["iterations"] = iterations;
            d["kind"] = kind;
            d["gap"] = gap;
            d["tolerance"] = tolerance;
        }
        return d;
    }

    // Evaluator output at local policy p for seat's request (both seats' typed values, or history values).
    py::list boundary_values(const Array& p, int seat) override {
        const auto pl = local(checked(data->game, p, "policy"));
        py::list out;
        if constexpr (std::is_same_v<E, External>) throw std::logic_error("external boundaries have no native values");
        else {
            auto batch = solver.prepare(pl.data(), seat);
            if (!batch.empty()) {
                py::gil_scoped_release release;
                solver.evaluator().evaluate(batch, solver.responses(), solver.mutable_work());
            }
            const auto& boundary = solver.forest().boundary();
            for (std::size_t b = 0; b < boundary.size(); ++b) {
                py::dict d;
                d["observation"] = boundary[b].observation;
                for (int s = 0; s < 2; ++s) {
                    const auto o = solver.type_offset(s, b);
                    const auto t = static_cast<py::ssize_t>(boundary[b].types[s]);
                    d[s == 0 ? "range0" : "range1"] = numpy(solver.ranges(s).data() + o, {t});
                    d[s == 0 ? "mass0" : "mass1"] = numpy(solver.masses(s).data() + o, {t});
                    d[s == 0 ? "values0" : "values1"] = numpy(solver.values(s).data() + o, {t});
                }
                if constexpr (E::history_resolved)
                    d["history"] = numpy(solver.responses()[b].history, {static_cast<py::ssize_t>(boundary[b].histories())});
                if constexpr (std::is_same_v<E, NestedEquilibrium<R, M>>)
                    d["gap"] = solver.evaluator().solver(b).gap();
                out.append(d);
            }
        }
        return out;
    }
};

void apply_adaptive(SearchConfig& cfg, const py::dict& d) {
    for (auto item : d) {
        const auto key = item.first.cast<std::string>();
        auto v = item.second;
        if (key == "rule") cfg.budget_rule = v.cast<int>();
        else if (key == "low") cfg.budget_low = v.cast<int>();
        else if (key == "high") cfg.budget_high = v.cast<int>();
        else if (key == "check") cfg.budget_check = v.cast<int>();
        else if (key == "reuse") cfg.try_reuse = v.cast<bool>();
        else if (key == "threshold") cfg.signal_threshold = v.cast<double>();
        else if (key == "tolerance") cfg.accept_tolerance = v.cast<double>();
        else if (key == "power") cfg.tolerance_power = v.cast<double>();
        else if (key == "budget") cfg.error_budget = v.cast<double>();
        else if (key == "tremble") cfg.tremble = v.cast<double>();
        else if (key == "tremble_tolerance") cfg.tremble_tolerance = v.cast<double>();
        else if (key == "replay_log") cfg.replay_log = v.cast<bool>();
        else if (key == "oracle") cfg.oracle = v.cast<bool>();
        else if (key == "commitments") cfg.commitments = v.cast<bool>();
        else if (key == "neural") cfg.neural = v.cast<bool>();
        else if (key == "neural_init") cfg.neural_init = v.cast<bool>();
        else if (key == "neural_values") cfg.neural_values = v.cast<bool>();
        else if (key == "forget") cfg.forget = v.cast<bool>();
        else if (key == "regret_scale") cfg.neural_regret_scale = v.cast<double>();
        else if (key == "clock") cfg.neural_clock = v.cast<int>();
        else throw std::invalid_argument("unknown adaptive setting " + key);
    }
}

template <GameRules R, bool M>
std::unique_ptr<AnySearch> make_search(std::shared_ptr<GameData<R>> g, Horizon h, std::vector<double> bp,
                                       const std::string& boundary, SearchConfig cfg) {
    if (boundary == "profile") return std::make_unique<SearchImpl<R, M, FixedProfile<R, M>>>(g, std::move(h), std::move(bp), cfg);
    if (boundary == "typed-profile")
        return std::make_unique<SearchImpl<R, M, FixedProfile<R, M, true>>>(g, std::move(h), std::move(bp), cfg);
    if (boundary == "nested")
        return std::make_unique<SearchImpl<R, M, NestedEquilibrium<R, M>>>(g, std::move(h), std::move(bp), cfg);
    if (boundary == "external") return std::make_unique<SearchImpl<R, M, External>>(g, std::move(h), std::move(bp), cfg);
    throw std::invalid_argument("boundary must be profile, typed-profile, nested or external");
}

template <GameRules R>
std::vector<double> uniform_policy(const ImplicitGame<R>& game) {
    std::vector<double> zeros(game.rows() * static_cast<std::size_t>(game.width()), 0.), p(zeros.size());
    normalize_policy(zeros.data(), p.data(), game.counts().data(), game.rows(), static_cast<std::size_t>(game.width()));
    return p;
}

class Search {
public:
    Search(const std::string& name, const std::string& topology, const py::object& horizon, const std::string& boundary,
           const std::optional<Array>& blueprint, int nested_iterations, double nested_tolerance, int nested_check,
           bool nested_cache, double provisional_tolerance, const std::optional<py::dict>& adaptive) {
        if (topology != "procedural" && topology != "materialized")
            throw std::invalid_argument("topology must be procedural or materialized");
        SearchConfig cfg{nested_iterations, nested_tolerance, nested_check, nested_cache, provisional_tolerance};
        if (adaptive) apply_adaptive(cfg, *adaptive);
        impl_ = std::visit(
            [&](const auto& g) {
                using R = typename std::decay_t<decltype(*g)>::Rules;
                Horizon h = parse_horizon(g->game, horizon);
                std::vector<double> bp = blueprint ? std::vector<double>(checked(g->game, *blueprint, "blueprint"),
                                                                         checked(g->game, *blueprint, "blueprint") +
                                                                             g->game.rows() * static_cast<std::size_t>(g->game.width()))
                                                   : uniform_policy(g->game);
                py::gil_scoped_release release;
                return topology == "materialized" ? make_search<R, true>(g, std::move(h), std::move(bp), boundary, cfg)
                                                  : make_search<R, false>(g, std::move(h), std::move(bp), boundary, cfg);
            },
            game_named(name));
    }
    AnySearch& impl() { return *impl_; }

private:
    std::unique_ptr<AnySearch> impl_;
};

template <GameRules R>
std::size_t boundary_index(const Forest<R>& prefix, std::int32_t observation, const Array& range0, const Array& range1) {
    std::size_t b = 0;
    while (b < prefix.boundary().size() && prefix.boundary()[b].observation != observation) ++b;
    if (b == prefix.boundary().size()) throw std::invalid_argument("observation is not a boundary state");
    const auto& st = prefix.boundary()[b];
    if (range0.size() != st.types[0] || range1.size() != st.types[1])
        throw std::invalid_argument("ranges must have one entry per boundary type");
    return b;
}


// S7: exact local checks and solves at arbitrary ranges, with one forest and continuation solver per boundary state
// kept for the object's lifetime (procedural topology; discovery is paid once).
struct AnyLocal {
    virtual ~AnyLocal() = default;
    virtual py::dict check(std::int32_t observation, const Array& r0, const Array& r1, const Array& policy) = 0;
    virtual py::dict solve(std::int32_t observation, const Array& r0, const Array& r1, int iterations, double tolerance,
                           int check, const std::optional<Array>& init, double regret_scale, std::int64_t clock) = 0;
    virtual py::list rows() = 0;
};

template <GameRules R>
struct LocalImpl final : AnyLocal {
    LocalImpl(std::shared_ptr<GameData<R>> g, Horizon h) : data(std::move(g)), prefix(Forest<R>::prefix(data->game, std::move(h))) {
        solvers.resize(prefix.boundary().size());
    }
    std::shared_ptr<GameData<R>> data;
    Forest<R> prefix;
    std::vector<std::unique_ptr<ContinuationSolver<R, false>>> solvers;

    ContinuationSolver<R, false>& at(std::int32_t observation, const Array& r0, const Array& r1) {
        const std::size_t b = boundary_index(prefix, observation, r0, r1);
        if (!solvers[b]) {
            solvers[b] = std::make_unique<ContinuationSolver<R, false>>(prefix, b);
            solvers[b]->set_oracle(false);
        }
        return *solvers[b];
    }
    py::dict outputs(ContinuationSolver<R, false>& solver) {
        py::dict d;
        const auto& st = solver.state();
        std::vector<double> on[2] = {std::vector<double>(static_cast<std::size_t>(st.types[0])),
                                     std::vector<double>(static_cast<std::size_t>(st.types[1]))};
        solver.onpolicy_values(on[0].data(), on[1].data());
        for (int s = 0; s < 2; ++s) {
            const auto t = static_cast<py::ssize_t>(st.types[s]);
            d[s == 0 ? "values0" : "values1"] = numpy(solver.values(s).data(), {t});
            d[s == 0 ? "best0" : "best1"] = numpy(solver.best(s).data(), {t});
            d[s == 0 ? "onpolicy0" : "onpolicy1"] = numpy(on[s].data(), {t});
            d[s == 0 ? "mass0" : "mass1"] = numpy(solver.mass(s).data(), {t});
        }
        d["gap"] = solver.gap();
        return d;
    }
    py::dict check(std::int32_t observation, const Array& r0, const Array& r1, const Array& policy) override {
        auto& solver = at(observation, r0, r1);
        const std::size_t w = static_cast<std::size_t>(data->game.width());
        if (static_cast<std::size_t>(policy.size()) != solver.forest().rows() * w) throw std::invalid_argument("policy shape");
        Work work;
        {
            py::gil_scoped_release release;
            solver.candidate(policy.data(), r0.data(), r1.data(), work);
        }
        auto d = outputs(solver);
        d["histories"] = work.provisional_histories;
        return d;
    }
    py::dict solve(std::int32_t observation, const Array& r0, const Array& r1, int iterations, double tolerance, int check,
                   const std::optional<Array>& init, double regret_scale, std::int64_t clock) override {
        auto& solver = at(observation, r0, r1);
        const std::size_t w = static_cast<std::size_t>(data->game.width());
        const std::size_t n = solver.forest().rows();
        Work work;
        double initial = std::numeric_limits<double>::quiet_NaN();
        if (init) {
            if (static_cast<std::size_t>(init->size()) != n * w) throw std::invalid_argument("init shape");
            initial = solver.candidate(init->data(), r0.data(), r1.data(), work);
        }
        const std::uint64_t pre = work.provisional_histories;
        const WarmStart warm{init ? init->data() : nullptr, regret_scale, clock};
        const int chunk = check > 0 ? check : 16;
        {
            py::gil_scoped_release release;
            solver.solve_adaptive(r0.data(), r1.data(), iterations, tolerance > 0. ? chunk : std::numeric_limits<int>::max(),
                                  chunk, [&] { return tolerance > 0. && solver.gap() <= tolerance; }, work, true, &warm);
        }
        auto d = outputs(solver);
        d["policy"] = numpy(solver.policy().data(), {static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(w)});
        d["initial_gap"] = initial;
        d["initial_histories"] = pre;
        d["iterations"] = solver.iterations();
        d["accepted_early"] = solver.accepted_early();
        d["work"] = work_dict(work);
        return d;
    }
    py::list rows() override {
        py::list out;
        for (std::size_t b = 0; b < prefix.boundary().size(); ++b) {
            if (!solvers[b]) {
                solvers[b] = std::make_unique<ContinuationSolver<R, false>>(prefix, b);
                solvers[b]->set_oracle(false);
            }
            py::dict d;
            d["observation"] = prefix.boundary()[b].observation;
            d["rows"] = solvers[b]->forest().global_of();
            d["histories"] = solvers[b]->forest().histories();
            out.append(d);
        }
        return out;
    }
};

class Local {
public:
    Local(const std::string& name, const py::object& horizon) {
        impl_ = std::visit(
            [&](const auto& g) -> std::unique_ptr<AnyLocal> {
                using R = typename std::decay_t<decltype(*g)>::Rules;
                return std::make_unique<LocalImpl<R>>(g, parse_horizon(g->game, horizon));
            },
            game_named(name));
    }
    AnyLocal& impl() { return *impl_; }

private:
    std::unique_ptr<AnyLocal> impl_;
};

}  // namespace

PYBIND11_MODULE(negamix_search, m) {
    m.attr("engine_version") = std::string(negamix::engine_version);
    m.doc() = "Native depth-limited recursive PDCFR+ search with exact boundaries";

    py::class_<Local>(m, "Local")
        .def(py::init<const std::string&, const py::object&>(), py::arg("game"), py::arg("horizon"))
        .def("check", [](Local& l, std::int32_t o, const Array& r0, const Array& r1, const Array& p) { return l.impl().check(o, r0, r1, p); })
        .def("solve",
             [](Local& l, std::int32_t o, const Array& r0, const Array& r1, int iterations, double tolerance, int check,
                const std::optional<Array>& init, double regret_scale, std::int64_t clock) {
                 return l.impl().solve(o, r0, r1, iterations, tolerance, check, init, regret_scale, clock);
             },
             py::arg("observation"), py::arg("range0"), py::arg("range1"), py::arg("iterations") = 256,
             py::arg("tolerance") = 0., py::arg("check") = 0, py::arg("init_policy") = py::none(),
             py::arg("regret_scale") = 0., py::arg("clock") = 0)
        .def("rows", [](Local& l) { return l.impl().rows(); });
    py::class_<Search>(m, "Search")
        .def(py::init<const std::string&, const std::string&, const py::object&, const std::string&,
                      const std::optional<Array>&, int, double, int, bool, double, const std::optional<py::dict>&>(),
             py::arg("game"), py::arg("topology") = "procedural", py::arg("horizon") = "full",
             py::arg("boundary") = "profile", py::arg("blueprint") = py::none(), py::arg("nested_iterations") = 256,
             py::arg("nested_tolerance") = 0., py::arg("nested_check") = 0, py::arg("nested_cache") = true,
             py::arg("provisional_tolerance") = 0., py::arg("adaptive") = py::none())
        .def("advance", [](Search& s, std::int64_t n) { s.impl().advance(n); })
        .def("begin_round", [](Search& s) { s.impl().begin_round(); })
        .def("prepare", [](Search& s, int seat) { return s.impl().prepare(seat); })
        .def("finish", [](Search& s, int seat, const py::list& v) { return s.impl().finish(seat, v); })
        .def("seat_backup", [](Search& s, const Array& p, int seat) { return s.impl().seat_backup(p, seat); })
        .def("stitch", [](Search& s, bool average) { return s.impl().stitch(average); }, py::arg("average") = true)
        .def("stitch_accumulated", [](Search& s) { return s.impl().stitch_accumulated(); })
        .def("state", [](Search& s) { return s.impl().state(); })
        .def("set_state",
             [](Search& s, const Array& a, const Array& b, const Array& c, const Array& d, const Int64& clock,
                std::int64_t rounds, const std::optional<Array>& evaluator, const std::optional<Array>& work) {
                 s.impl().set_state(a, b, c, d, clock, rounds, evaluator, work);
             },
             py::arg("current"), py::arg("regret"), py::arg("average"), py::arg("innovation"), py::arg("clock"),
             py::arg("rounds"), py::arg("evaluator") = py::none(), py::arg("work") = py::none())
        .def("transfer", [](Search& s, Search& old, const std::string& mode) { return s.impl().transfer(old.impl(), mode); })
        .def("work", [](Search& s) { return s.impl().work(); })
        .def("deploy_work", [](Search& s) { return s.impl().deploy_work(); })
        .def("memory", [](Search& s) { return s.impl().memory(); })
        .def("info", [](Search& s) { return s.impl().info(); })
        .def("boundary_values", [](Search& s, const Array& p, int seat) { return s.impl().boundary_values(p, seat); })
        .def("last_evaluations", [](Search& s) { return s.impl().last_evaluations(); })
        .def("evaluation_log", [](Search& s) { return s.impl().evaluation_log(); })
        .def("stitch_replay", [](Search& s) { return s.impl().stitch_replay(); })
        .def("replay_info", [](Search& s) { return s.impl().replay_info(); })
        .def("set_accumulation", [](Search& s, const std::vector<std::uint8_t>& mask) { s.impl().set_accumulation(mask); })
        .def("commitments", [](Search& s) { return s.impl().commitments(); })
        .def("set_neural", [](Search& s, py::object fn) { s.impl().set_neural(std::move(fn)); })
        .def("set_observer", [](Search& s, py::object fn) { s.impl().set_observer(std::move(fn)); })
        .def("continuation_rows", [](Search& s) { return s.impl().continuation_rows(); })
        .def("neural_peak_bytes", [](Search& s) { return s.impl().neural_peak_bytes(); })
        .def("neural_log", [](Search& s) { return s.impl().neural_log(); })
        .def_property_readonly("rounds", [](Search& s) { return s.impl().rounds(); });

    m.def("game_info", [](const std::string& name) {
        return std::visit(
            [](const auto& g) {
                const auto& game = g->game;
                py::dict d;
                const std::size_t n = game.rows();
                py::array_t<std::int64_t> groups({n, std::size_t{2}}), parents({n, std::size_t{2}});
                for (std::size_t i = 0; i < n; ++i) {
                    groups.mutable_data()[2 * i] = game.groups()[i][0];
                    groups.mutable_data()[2 * i + 1] = game.groups()[i][1];
                    parents.mutable_data()[2 * i] = game.parents()[i].info;
                    parents.mutable_data()[2 * i + 1] = game.parents()[i].action;
                }
                py::list paths;
                for (const auto& p : game.public_paths()) paths.append(py::tuple(py::cast(p)));
                d["groups"] = groups;
                d["parents"] = parents;
                d["counts"] = numpy(game.counts().data(), {static_cast<py::ssize_t>(n)});
                d["seats"] = numpy(game.seats().data(), {static_cast<py::ssize_t>(n)});
                d["width"] = game.width();
                d["paths"] = paths;
                d["depths"] = g->depths;
                d["histories"] = game.histories();
                d["observations"] = game.observations();
                d["representation_bytes"] = game.representation_bytes();
                d["history_array_bytes"] = g->arrays.arrays().bytes();
                // Public symbol of each action slot at every observation (-1: private edge).
                std::vector<std::vector<int>> symbols(static_cast<std::size_t>(game.observations()));
                using Ctx = typename std::decay_t<decltype(game)>::Ctx;
                using Rules = typename std::decay_t<decltype(*g)>::Rules;
                auto walk = [&](auto&& self, const Ctx& ctx) -> void {
                    const int actor = Rules::actor(ctx.state);
                    if (actor == terminal_actor) return;
                    EdgeBuffer<Rules> edges;
                    game.expand(ctx, edges);
                    const std::int32_t info = actor >= 0 ? game.info(ctx) : -1;
                    if (actor >= 0) {
                        auto& s = symbols[static_cast<std::size_t>(game.observation(ctx))];
                        if (s.empty())
                            for (const auto& e : edges) s.push_back(e.symbol);
                    }
                    for (std::size_t a = 0; a < edges.size(); ++a)
                        self(self, game.child(ctx, static_cast<int>(a), edges[a], actor, info));
                };
                walk(walk, game.root());
                d["symbols"] = symbols;
                return d;
            },
            game_named(name));
    });
    // S3 hook: the explicit cut set obtained by deepening one boundary public state by one decision level.
    m.def("deepen_at", [](const std::string& name, const py::object& horizon, std::int32_t observation) {
        return std::visit(
            [&](const auto& g) {
                const auto h = deepen_at(g->game, parse_horizon(g->game, horizon), observation);
                std::vector<std::int32_t> cut;
                for (std::size_t o = 0; o < h.cut.size(); ++o)
                    if (h.cut[o]) cut.push_back(static_cast<std::int32_t>(o));
                return cut;
            },
            game_named(name));
    });
    m.def("best_responses", [](const std::string& name, const Array& p) {
        return std::visit(
            [&](const auto& g) {
                const double* data = checked(g->game, p, "policy");
                std::array<double, 2> v;
                {
                    py::gil_scoped_release release;
                    std::lock_guard guard(g->lock);
                    v = g->arrays.best_responses(data);
                }
                return py::make_tuple(v[0], v[1]);
            },
            game_named(name));
    });
    m.def("exploit", [](const std::string& name, const Array& p) {
        return std::visit(
            [&](const auto& g) {
                const double* data = checked(g->game, p, "policy");
                py::gil_scoped_release release;
                std::lock_guard guard(g->lock);
                return g->arrays.exploit(data);
            },
            game_named(name));
    });
    m.def("counterfactual_values", [](const std::string& name, const Array& p, int seat) {
        return std::visit(
            [&](const auto& g) {
                const double* data = checked(g->game, p, "policy");
                const std::size_t n = g->game.rows() * static_cast<std::size_t>(g->game.width());
                Array q({g->game.rows(), static_cast<std::size_t>(g->game.width())});
                double root;
                {
                    py::gil_scoped_release release;
                    std::lock_guard guard(g->lock);
                    g->arrays.forward(data);
                    root = g->arrays.evaluate(data, seat);
                    std::copy_n(g->arrays.workspace().q.data(), n, q.mutable_data());
                }
                return py::make_tuple(root, q);
            },
            game_named(name));
    });
    m.def("reach_statistics", [](const std::string& name, const Array& p) {
        return std::visit(
            [&](const auto& g) {
                const double* data = checked(g->game, p, "policy");
                auto st = reach_statistics(g->game, data);
                py::dict d;
                d["mass"] = numpy(st.mass.data(), {static_cast<py::ssize_t>(st.mass.size())});
                d["own"] = numpy(st.own.data(), {static_cast<py::ssize_t>(st.own.size())});
                d["public_reach"] = numpy(st.public_reach.data(), {static_cast<py::ssize_t>(st.public_reach.size())});
                return d;
            },
            game_named(name));
    });
    m.def("sequence_values", [](const std::string& name, const Array& p) {
        return std::visit(
            [&](const auto& g) {
                const double* data = checked(g->game, p, "policy");
                std::vector<double> out(g->game.rows() * static_cast<std::size_t>(g->game.width()));
                const auto roots = sequence_values(g->game, data, out.data());
                return py::make_tuple(numpy(out.data(), {static_cast<py::ssize_t>(g->game.rows()), static_cast<py::ssize_t>(g->game.width())}),
                                      py::make_tuple(roots[0], roots[1]));
            },
            game_named(name));
    });
    // Terminal histories in depth-first order: absolute chance, player-0 payoff (payoff / units) and each seat's
    // last own sequence (row, action; -1 when the seat has not acted). Sequence-form oracles (D2) are built on these.
    m.def("terminals", [](const std::string& name) {
        return std::visit(
            [&](const auto& g) {
                using Rules = typename std::decay_t<decltype(*g)>::Rules;
                using Ctx = typename std::decay_t<decltype(g->game)>::Ctx;
                const auto& game = g->game;
                std::vector<double> chance, payoff;
                std::vector<std::int64_t> seq;
                auto walk = [&](auto&& self, const Ctx& ctx) -> void {
                    const int actor = Rules::actor(ctx.state);
                    if (actor == terminal_actor) {
                        chance.push_back(ctx.chance);
                        payoff.push_back(Rules::payoff(ctx.state) / game.rules().units());
                        for (int s = 0; s < 2; ++s) {
                            seq.push_back(ctx.seq[s].info);
                            seq.push_back(ctx.seq[s].action);
                        }
                        return;
                    }
                    EdgeBuffer<Rules> edges;
                    game.expand(ctx, edges);
                    const std::int32_t info = actor >= 0 ? game.info(ctx) : -1;
                    for (std::size_t a = 0; a < edges.size(); ++a)
                        self(self, game.child(ctx, static_cast<int>(a), edges[a], actor, info));
                };
                walk(walk, game.root());
                const auto t = static_cast<py::ssize_t>(chance.size());
                py::dict d;
                d["chance"] = numpy(chance.data(), {t});
                d["payoff"] = numpy(payoff.data(), {t});
                d["seq"] = numpy(seq.data(), {t, py::ssize_t{2}, py::ssize_t{2}});
                return d;
            },
            game_named(name));
    });
    m.def("brute_counterfactual_values", [](const std::string& name, const Array& p, int seat) {
        return std::visit(
            [&](const auto& g) {
                const double* data = checked(g->game, p, "policy");
                auto q = brute_counterfactual_values(g->game, data, seat);
                return numpy(q.data(), {static_cast<py::ssize_t>(g->game.rows()), static_cast<py::ssize_t>(g->game.width())});
            },
            game_named(name));
    });
    // S4b control: solve at ranges (a0, a1), then re-evaluate that solution at (b0, b1) (the reuse path): gap, trembled
    // gap and typed values of the reused continuation.
    m.def(
        "reuse_probe",
        [](const std::string& name, const py::object& horizon, std::int32_t observation, const Array& a0, const Array& a1,
           const Array& b0, const Array& b1, int iterations, double tremble) {
            return std::visit(
                [&](const auto& g) -> py::dict {
                    using R = typename std::decay_t<decltype(*g)>::Rules;
                    auto prefix = Forest<R>::prefix(g->game, parse_horizon(g->game, horizon));
                    std::size_t b = 0;
                    while (b < prefix.boundary().size() && prefix.boundary()[b].observation != observation) ++b;
                    if (b == prefix.boundary().size()) throw std::invalid_argument("observation is not a boundary state");
                    ContinuationSolver<R, false> solver(prefix, b);
                    SearchConfig cfg{iterations, 0., 0, false};
                    Work work;
                    solver.solve(a0.data(), a1.data(), cfg, work);
                    py::dict d;
                    d["solve_gap"] = solver.gap();
                    d["solve_values0"] = solver.values(0);
                    solver.provisional(b0.data(), b1.data(), work);
                    d["reuse_gap"] = solver.gap();
                    d["reuse_values0"] = solver.values(0);
                    d["reuse_values1"] = solver.values(1);
                    d["reuse_mass0"] = solver.mass(0);
                    d["trembled_gap"] = tremble != 0. ? solver.trembled_gap(tremble, work) : std::numeric_limits<double>::quiet_NaN();
                    d["channels0"] = prefix.boundary()[b].channel_of_type[0];
                    return d;
                },
                game_named(name));
        },
        py::arg("game"), py::arg("horizon"), py::arg("observation"), py::arg("a0"), py::arg("a1"), py::arg("b0"),
        py::arg("b1"), py::arg("iterations") = 256, py::arg("tremble") = 0.);
    // Nested solve of one boundary state's continuation at given ranges (zero-range probes, LP comparisons).
    m.def(
        "nested_solve",
        [](const std::string& name, const py::object& horizon, std::int32_t observation, const Array& range0,
           const Array& range1, int iterations, double tolerance, int check, const std::string& topology) {
            return std::visit(
                [&](const auto& g) -> py::dict {
                    using R = typename std::decay_t<decltype(*g)>::Rules;
                    auto prefix = Forest<R>::prefix(g->game, parse_horizon(g->game, horizon));
                    std::size_t b = 0;
                    while (b < prefix.boundary().size() && prefix.boundary()[b].observation != observation) ++b;
                    if (b == prefix.boundary().size()) throw std::invalid_argument("observation is not a boundary state");
                    const auto& st = prefix.boundary()[b];
                    if (range0.size() != st.types[0] || range1.size() != st.types[1])
                        throw std::invalid_argument("ranges must have one entry per boundary type");
                    SearchConfig cfg{iterations, tolerance, check, false};
                    Work work;
                    py::dict d;
                    auto run = [&](auto& solver) {
                        {
                            py::gil_scoped_release release;
                            solver.solve(range0.data(), range1.data(), cfg, work);
                        }
                        const std::size_t w = static_cast<std::size_t>(g->game.width());
                        Array policy({g->game.rows(), w});
                        auto bp = uniform_policy(g->game);
                        std::copy(bp.begin(), bp.end(), policy.mutable_data());
                        solver.deploy(policy.mutable_data());
                        for (int s = 0; s < 2; ++s) {
                            const auto t = static_cast<py::ssize_t>(st.types[s]);
                            d[s == 0 ? "values0" : "values1"] = numpy(solver.values(s).data(), {t});
                            d[s == 0 ? "best0" : "best1"] = numpy(solver.best(s).data(), {t});
                            d[s == 0 ? "mass0" : "mass1"] = numpy(solver.mass(s).data(), {t});
                            d[s == 0 ? "channels0" : "channels1"] = st.channel_of_type[s];
                        }
                        d["gap"] = solver.gap();
                        d["iterations"] = solver.iterations();
                        d["policy"] = policy;
                        d["work"] = work_dict(work);
                    };
                    if (topology == "materialized") {
                        ContinuationSolver<R, true> solver(prefix, b);
                        run(solver);
                    } else {
                        ContinuationSolver<R, false> solver(prefix, b);
                        run(solver);
                    }
                    return d;
                },
                game_named(name));
        },
        py::arg("game"), py::arg("horizon"), py::arg("observation"), py::arg("range0"), py::arg("range1"),
        py::arg("iterations") = 256, py::arg("tolerance") = 0., py::arg("check") = 0, py::arg("topology") = "procedural");

    // ---------------------------------------------------------------- S7: local targets, exact checks, windows
    // local_solve: one nested PDCFR+ solve of a boundary state's continuation at given ranges (target generation and
    // S7e warm starts). init_policy: local rows x width (the S6/S7e initial current policy); regret_scale / clock: S7e
    // compatible regrets and clock offset. Returns the local policy and its global rows, the exact conditional gap, the
    // typed best-response values (values*), on-policy typed values (onpolicy*), masses, the initial policy's gap.
    m.def(
        "local_solve",
        [](const std::string& name, const py::object& horizon, std::int32_t observation, const Array& range0,
           const Array& range1, int iterations, double tolerance, int check, const std::string& topology,
           const std::optional<Array>& init_policy, double regret_scale, std::int64_t clock) {
            return std::visit(
                [&](const auto& g) -> py::dict {
                    using R = typename std::decay_t<decltype(*g)>::Rules;
                    auto prefix = Forest<R>::prefix(g->game, parse_horizon(g->game, horizon));
                    const std::size_t b = boundary_index(prefix, observation, range0, range1);
                    py::dict d;
                    auto run = [&](auto& solver) {
                        const std::size_t w = static_cast<std::size_t>(g->game.width());
                        const std::size_t rows = solver.forest().rows();
                        Work work;
                        double initial = std::numeric_limits<double>::quiet_NaN();
                        if (init_policy) {
                            if (static_cast<std::size_t>(init_policy->size()) != rows * w) throw std::invalid_argument("init shape");
                            initial = solver.candidate(init_policy->data(), range0.data(), range1.data(), work);
                        }
                        const WarmStart warm{init_policy ? init_policy->data() : nullptr, regret_scale, clock};
                        const int chunk = check > 0 ? check : 16;
                        {
                            py::gil_scoped_release release;
                            solver.solve_adaptive(range0.data(), range1.data(), iterations,
                                                  tolerance > 0. ? chunk : std::numeric_limits<int>::max(), chunk,
                                                  [&] { return tolerance > 0. && solver.gap() <= tolerance; }, work, true,
                                                  &warm);
                        }
                        const auto& st = solver.state();
                        std::vector<double> on[2] = {std::vector<double>(static_cast<std::size_t>(st.types[0])),
                                                     std::vector<double>(static_cast<std::size_t>(st.types[1]))};
                        solver.onpolicy_values(on[0].data(), on[1].data());
                        for (int s = 0; s < 2; ++s) {
                            const auto t = static_cast<py::ssize_t>(st.types[s]);
                            d[s == 0 ? "values0" : "values1"] = numpy(solver.values(s).data(), {t});
                            d[s == 0 ? "onpolicy0" : "onpolicy1"] = numpy(on[s].data(), {t});
                            d[s == 0 ? "mass0" : "mass1"] = numpy(solver.mass(s).data(), {t});
                            d[s == 0 ? "channels0" : "channels1"] = st.channel_of_type[s];
                        }
                        d["policy"] = numpy(solver.policy().data(), {static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(w)});
                        d["rows"] = solver.forest().global_of();
                        d["gap"] = solver.gap();
                        d["initial_gap"] = initial;
                        d["iterations"] = solver.iterations();
                        d["accepted_early"] = solver.accepted_early();
                        d["work"] = work_dict(work);
                    };
                    if (topology == "materialized") {
                        ContinuationSolver<R, true> solver(prefix, b);
                        run(solver);
                    } else {
                        ContinuationSolver<R, false> solver(prefix, b);
                        run(solver);
                    }
                    return d;
                },
                game_named(name));
        },
        py::arg("game"), py::arg("horizon"), py::arg("observation"), py::arg("range0"), py::arg("range1"),
        py::arg("iterations") = 256, py::arg("tolerance") = 0., py::arg("check") = 0, py::arg("topology") = "procedural",
        py::arg("init_policy") = py::none(), py::arg("regret_scale") = 0., py::arg("clock") = 0);

    // check_continuation: the exact typed best-response check of a given continuation (local rows x width) at given
    // ranges: conditional gap, typed best-response values, on-policy values, masses, and the check's working set.
    m.def(
        "check_continuation",
        [](const std::string& name, const py::object& horizon, std::int32_t observation, const Array& range0,
           const Array& range1, const Array& policy, const std::string& topology) {
            return std::visit(
                [&](const auto& g) -> py::dict {
                    using R = typename std::decay_t<decltype(*g)>::Rules;
                    auto prefix = Forest<R>::prefix(g->game, parse_horizon(g->game, horizon));
                    const std::size_t b = boundary_index(prefix, observation, range0, range1);
                    py::dict d;
                    auto run = [&](auto& solver) {
                        const std::size_t w = static_cast<std::size_t>(g->game.width());
                        if (static_cast<std::size_t>(policy.size()) != solver.forest().rows() * w) throw std::invalid_argument("policy shape");
                        Work work;
                        solver.candidate(policy.data(), range0.data(), range1.data(), work);
                        const auto& st = solver.state();
                        std::vector<double> on[2] = {std::vector<double>(static_cast<std::size_t>(st.types[0])),
                                                     std::vector<double>(static_cast<std::size_t>(st.types[1]))};
                        solver.onpolicy_values(on[0].data(), on[1].data());
                        for (int s = 0; s < 2; ++s) {
                            const auto t = static_cast<py::ssize_t>(st.types[s]);
                            d[s == 0 ? "values0" : "values1"] = numpy(solver.values(s).data(), {t});
                            d[s == 0 ? "best0" : "best1"] = numpy(solver.best(s).data(), {t});
                            d[s == 0 ? "onpolicy0" : "onpolicy1"] = numpy(on[s].data(), {t});
                            d[s == 0 ? "mass0" : "mass1"] = numpy(solver.mass(s).data(), {t});
                        }
                        d["gap"] = solver.gap();
                        d["histories"] = work.provisional_histories;
                        d["topology_bytes"] = solver.topology_bytes();
                        d["scratch_bytes"] = solver.scratch_bytes();
                        d["table_bytes"] = solver.strategic_bytes();
                    };
                    if (topology == "materialized") {
                        ContinuationSolver<R, true> solver(prefix, b);
                        solver.set_oracle(false);
                        run(solver);
                    } else {
                        ContinuationSolver<R, false> solver(prefix, b);
                        solver.set_oracle(false);
                        run(solver);
                    }
                    return d;
                },
                game_named(name));
        },
        py::arg("game"), py::arg("horizon"), py::arg("observation"), py::arg("range0"), py::arg("range1"), py::arg("policy"),
        py::arg("topology") = "procedural");

    // window_correct (S7d prototype): PDCFR+ on the window of a boundary state's continuation above `inner` (a horizon,
    // e.g. 'd4'), valued at the inner boundary by provider(queries) -> [(v0, v1)] (typed conditional values, native
    // units), one call per seat update. Returns the window's average policy (local window rows x width), its global
    // rows, the inner boundary states with their ranges under that policy, storage and work.
    m.def(
        "window_correct",
        [](const std::string& name, const py::object& horizon, std::int32_t observation, const Array& range0,
           const Array& range1, const py::object& inner, int iterations, py::object provider, const std::string& topology) {
            return std::visit(
                [&](const auto& g) -> py::dict {
                    using R = typename std::decay_t<decltype(*g)>::Rules;
                    auto prefix = Forest<R>::prefix(g->game, parse_horizon(g->game, horizon));
                    const std::size_t b = boundary_index(prefix, observation, range0, range1);
                    py::dict d;
                    WindowProvider call = [&](std::span<WindowQuery> qs) {
                        py::list items;
                        for (const auto& q : qs) {
                            py::dict x;
                            x["observation"] = q.state->observation;
                            x["channels0"] = q.state->channel_of_type[0];
                            x["channels1"] = q.state->channel_of_type[1];
                            for (int s = 0; s < 2; ++s) {
                                py::array_t<double> r(static_cast<py::ssize_t>(q.state->types[s]));
                                std::copy_n(q.range[s], q.state->types[s], r.mutable_data());
                                x[s == 0 ? "range0" : "range1"] = r;
                            }
                            items.append(x);
                        }
                        py::list res = provider(items);
                        if (res.size() != qs.size()) throw std::invalid_argument("one result per window query");
                        for (std::size_t i = 0; i < qs.size(); ++i) {
                            py::tuple t = res[i].cast<py::tuple>();
                            for (int s = 0; s < 2; ++s) {
                                auto v = t[s].cast<Array>();
                                if (v.size() != qs[i].state->types[s]) throw std::invalid_argument("values shape");
                                std::copy_n(v.data(), qs[i].state->types[s], qs[i].values[s]);
                            }
                        }
                    };
                    auto run = [&](auto& solver) {
                        Work work;
                        solver.solve(range0.data(), range1.data(), iterations, call, work);
                        const std::size_t w = static_cast<std::size_t>(g->game.width());
                        const std::size_t rows = solver.forest().rows();
                        d["policy"] = numpy(solver.policy().data(), {static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(w)});
                        d["rows"] = solver.forest().global_of();
                        py::list innerl;
                        for (const auto& q : solver.inner()) {
                            py::dict x;
                            x["observation"] = q.state->observation;
                            x["channels0"] = q.state->channel_of_type[0];
                            x["channels1"] = q.state->channel_of_type[1];
                            for (int s = 0; s < 2; ++s)
                                x[s == 0 ? "range0" : "range1"] = numpy(q.range[s], {static_cast<py::ssize_t>(q.state->types[s])});
                            innerl.append(x);
                        }
                        d["inner"] = innerl;
                        d["topology_bytes"] = solver.topology_bytes();
                        d["strategic_bytes"] = solver.strategic_bytes();
                        d["scratch_bytes"] = solver.scratch_bytes();
                        d["provider_calls"] = solver.provider_calls();
                        d["work"] = work_dict(work);
                    };
                    if (topology == "materialized") {
                        WindowSolver<R, true> solver(prefix, b, parse_horizon(g->game, inner));
                        run(solver);
                    } else {
                        WindowSolver<R, false> solver(prefix, b, parse_horizon(g->game, inner));
                        run(solver);
                    }
                    return d;
                },
                game_named(name));
        },
        py::arg("game"), py::arg("horizon"), py::arg("observation"), py::arg("range0"), py::arg("range1"), py::arg("inner"),
        py::arg("iterations"), py::arg("provider"), py::arg("topology") = "procedural");
}
