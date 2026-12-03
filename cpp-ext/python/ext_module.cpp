// SPDX-License-Identifier: BSL-1.0
// Python boundary of the engine extension: the pinned core's traversals (ImplicitGame, Procedural, Materialized,
// PDCFR+, best responses, history brute force) for the extension's games, with the pinned module's array conventions.
//   lp13       negamix::ext::games::LeducRanks<13>
//   lp3-ranks  negamix::ext::games::LeducRanks<3> (parity control against the pinned games::Leduc)
//   leduc      negamix::games::Leduc (the pinned rules, for the control)
//   mia_turn(previous, throws, continuation)  negamix::ext::games::MiaTurn, one turn of reduced Mia
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <string>
#include <variant>

#include <negamix/negamix.hpp>
#include <negamix/search/diagnostics.hpp>
#include <negamix_ext/games/leduc_ranks.hpp>
#include <negamix_ext/games/mia_turn.hpp>
#include <negamix_ext/inference/nnue.hpp>
#include <negamix_ext/search/streaming_check.hpp>
#include <negamix_ext/search/streaming_replay.hpp>
#include <negamix/search/horizon.hpp>

namespace py = pybind11;
using namespace negamix;

namespace {

using Array = py::array_t<double, py::array::c_style>;
using Int64 = py::array_t<std::int64_t, py::array::c_style>;

template <GameRules R>
struct Engine {
    Engine(R rules, bool materialized) : game(std::move(rules)), procedural(game) {
        if (materialized) arrays.emplace(game);
    }
    ImplicitGame<R> game;
    Procedural<R> procedural;
    std::optional<Materialized<R>> arrays;
};

using AnyEngine = std::variant<std::unique_ptr<Engine<ext::games::LeducRanks<13>>>,
                               std::unique_ptr<Engine<ext::games::LeducRanks<3>>>, std::unique_ptr<Engine<games::Leduc>>,
                               std::unique_ptr<Engine<ext::games::MiaTurn>>, std::unique_ptr<Engine<games::Kuhn>>,
                               std::unique_ptr<Engine<games::LD6>>>;

AnyEngine make(const std::string& name, bool materialized) {
    if (name == "lp13") return std::make_unique<Engine<ext::games::LeducRanks<13>>>(ext::games::LeducRanks<13>(), materialized);
    if (name == "lp3-ranks") return std::make_unique<Engine<ext::games::LeducRanks<3>>>(ext::games::LeducRanks<3>(), materialized);
    if (name == "leduc") return std::make_unique<Engine<games::Leduc>>(games::Leduc(), materialized);
    if (name == "kuhn") return std::make_unique<Engine<games::Kuhn>>(games::Kuhn(3), materialized);
    if (name == "kuhn13") return std::make_unique<Engine<games::Kuhn>>(games::Kuhn(13), materialized);
    if (name == "ld6") return std::make_unique<Engine<games::LD6>>(games::LD6(), materialized);
    throw std::invalid_argument("unknown extension game " + name);
}

class Game {
public:
    Game(const std::string& name, const std::string& topology) : name_(name) {
        if (topology != "procedural" && topology != "materialized")
            throw std::invalid_argument("topology must be 'procedural' or 'materialized'");
        engine_ = make(name, topology == "materialized");
    }
    Game(AnyEngine engine, std::string name) : name_(std::move(name)), engine_(std::move(engine)) {}
    template <class F>
    decltype(auto) with(F&& f) {
        return std::visit([&](auto& e) -> decltype(auto) { return f(*e); }, engine_);
    }
    std::size_t rows() { return with([](auto& e) { return e.game.rows(); }); }
    std::size_t width() { return with([](auto& e) { return static_cast<std::size_t>(e.game.width()); }); }
    const double* data(const Array& p) {
        if (p.ndim() != 2 || static_cast<std::size_t>(p.shape(0)) != rows() || static_cast<std::size_t>(p.shape(1)) != width())
            throw std::invalid_argument("policy must have shape (rows, width)");
        return p.data();
    }
    double* mutable_data(Array& a) {
        data(a);
        if (!a.writeable()) throw std::invalid_argument("array must be writeable");
        return a.mutable_data();
    }

    py::dict info() {
        return with([&](auto& e) {
            const auto& g = e.game;
            const std::size_t n = g.rows();
            Int64 groups({n, std::size_t{2}}), parents({n, std::size_t{2}}), counts(n), seats(n), occurrences(n);
            for (std::size_t i = 0; i < n; ++i) {
                groups.mutable_data()[2 * i] = g.groups()[i][0];
                groups.mutable_data()[2 * i + 1] = g.groups()[i][1];
                parents.mutable_data()[2 * i] = g.parents()[i].info;
                parents.mutable_data()[2 * i + 1] = g.parents()[i].action;
                counts.mutable_data()[i] = g.counts()[i];
                seats.mutable_data()[i] = g.seats()[i];
                occurrences.mutable_data()[i] = g.occurrences()[i];
            }
            py::list paths;
            for (const auto& path : g.public_paths()) paths.append(py::tuple(py::cast(path)));
            py::dict d;
            d["groups"] = groups;
            d["parents"] = parents;
            d["counts"] = counts;
            d["seats"] = seats;
            d["occurrences"] = occurrences;
            d["width"] = g.width();
            d["channels"] = g.channels();
            d["observations"] = g.observations();
            d["paths"] = paths;
            d["histories"] = g.histories();
            d["units"] = g.rules().units();
            d["max_depth"] = g.max_depth();
            return d;
        });
    }

    py::tuple seat_values(const Array& p, int seat) {
        const double* pd = data(p);
        Array q({rows(), width()});
        double root = 0.;
        with([&](auto& e) {
            Workspace* work;
            if (e.arrays) {
                e.arrays->forward(pd);
                root = e.arrays->evaluate(pd, seat);
                work = &e.arrays->workspace();
            } else {
                root = e.procedural.seat_values(pd, seat);
                work = &e.procedural.workspace();
            }
            std::copy(work->q.begin(), work->q.end(), q.mutable_data());
        });
        return py::make_tuple(root, q);
    }

    Array brute_counterfactual_values(const Array& p, int seat) {
        const double* pd = data(p);
        Array out({rows(), width()});
        with([&](auto& e) {
            const auto q = negamix::search::brute_counterfactual_values(e.game, pd, seat);
            std::copy(q.begin(), q.end(), out.mutable_data());
        });
        return out;
    }

    void advance(Array current, Array regret, Array average, Array innovation, std::int64_t start, std::int64_t end,
                 const std::string& schedule) {
        const std::size_t n = rows(), w = width();
        const StrategyView view{mutable_data(current), mutable_data(regret), mutable_data(average),
                                mutable_data(innovation), n, w};
        const AnySchedule sched = schedule_named(schedule);
        py::gil_scoped_release release;
        with([&](auto& e) {
            std::visit([&](const auto& s) {
                if (e.arrays) e.arrays->advance(view, s, start, end, 0, 0);
                else e.procedural.advance(view, s, start, end, 0, 0);
            }, sched);
        });
    }

    Array best_responses(const Array& p) {
        const double* pd = data(p);
        const auto v = with([&](auto& e) { return e.arrays ? e.arrays->best_responses(pd) : e.procedural.best_responses(pd); });
        Array out(2);
        out.mutable_data()[0] = v[0];
        out.mutable_data()[1] = v[1];
        return out;
    }

    // S8c: streaming exact check of a boundary state's continuation (horizon: 'd<k>' or a list of cut observations).
    // policy: a global (rows x width) array read only at the public states being expanded, or generator(rows) ->
    // (len(rows) x width) called once per expanded public state.
    py::dict streaming_check(const py::object& horizon, std::int32_t observation, const Array& r0, const Array& r1,
                             const py::object& source, const std::string& method) {
        return with([&](auto& e) -> py::dict {
            using R = typename std::decay_t<decltype(e.game)>::Rules;
            negamix::search::Horizon h;
            if (py::isinstance<py::str>(horizon)) {
                const auto spec = horizon.cast<std::string>();
                if (spec.size() < 2 || spec[0] != 'd') throw std::invalid_argument("horizon must be 'd<k>' or a cut list");
                h = negamix::search::balanced_horizon(e.game, std::stoi(spec.substr(1)));
            } else {
                h = negamix::search::explicit_horizon(static_cast<std::size_t>(e.game.observations()),
                                                      horizon.cast<std::vector<std::int32_t>>(), "explicit");
            }
            auto prefix = negamix::search::Forest<R>::prefix(e.game, h);
            std::size_t b = 0;
            while (b < prefix.boundary().size() && prefix.boundary()[b].observation != observation) ++b;
            if (b == prefix.boundary().size()) throw std::invalid_argument("observation is not a boundary state");
            const auto& state = prefix.boundary()[b];
            if (r0.size() != state.types[0] || r1.size() != state.types[1]) throw std::invalid_argument("range shapes");
            const auto& ctxs = prefix.boundary_contexts()[b];
            const std::size_t w = width();
            ext::search::Generator gen;
            Array stored;
            if (method != "replay-ranged" && (py::isinstance<Array>(source) || py::isinstance<py::array>(source))) {
                stored = source.cast<Array>();
                data(stored);
                gen = [&](std::span<const std::int32_t> rows, double* out) {
                    for (std::size_t k = 0; k < rows.size(); ++k)
                        std::copy_n(stored.data() + static_cast<std::size_t>(rows[k]) * w, w, out + k * w);
                };
            } else if (method != "replay-ranged") {
                gen = [&](std::span<const std::int32_t> rows, double* out) {
                    py::array_t<std::int32_t> ids(static_cast<py::ssize_t>(rows.size()));
                    std::copy(rows.begin(), rows.end(), ids.mutable_data());
                    const auto res = source(ids).template cast<Array>();
                    if (static_cast<std::size_t>(res.size()) != rows.size() * w) throw std::invalid_argument("generator shape");
                    std::copy_n(res.data(), res.size(), out);
                };
            }
            ext::search::StreamingResult r;
            if (method == "replay-ranged") {   // generator(rows, observation, range0, range1) by channel
                ext::search::RangedGenerator ranged = [&](std::int32_t obs, std::span<const double> a,
                                                          std::span<const double> b, std::span<const std::int32_t> rows,
                                                          double* out) {
                    py::array_t<std::int32_t> ids(static_cast<py::ssize_t>(rows.size()));
                    std::copy(rows.begin(), rows.end(), ids.mutable_data());
                    const auto res = source(ids, obs, py::array_t<double>(a.size(), a.data()),
                                            py::array_t<double>(b.size(), b.data())).template cast<Array>();
                    if (static_cast<std::size_t>(res.size()) != rows.size() * w) throw std::invalid_argument("generator shape");
                    std::copy_n(res.data(), res.size(), out);
                };
                ext::search::StreamingReplay<R> check(e.game, state, std::span(ctxs.data(), ctxs.size()));
                r = check.run(r0.data(), r1.data(), ranged);
            } else if (method == "replay") {
                ext::search::StreamingReplay<R> check(e.game, state, std::span(ctxs.data(), ctxs.size()));
                r = check.run(r0.data(), r1.data(), gen);
            } else if (method == "hold") {
                ext::search::StreamingCheck<R> check(e.game, state, std::span(ctxs.data(), ctxs.size()));
                r = check.run(r0.data(), r1.data(), gen);
            } else {
                throw std::invalid_argument("method must be 'replay', 'replay-ranged' or 'hold'");
            }
            py::dict d;
            d["gap"] = r.gap;
            for (int s = 0; s < 2; ++s) {
                d[s == 0 ? "values0" : "values1"] = py::array_t<double>(r.values[s].size(), r.values[s].data());
                d[s == 0 ? "mass0" : "mass1"] = py::array_t<double>(r.mass[s].size(), r.mass[s].data());
            }
            d["peak_bytes"] = r.peak_bytes;
            d["allocations"] = r.allocations;
            d["histories"] = r.histories;
            d["public_states"] = r.public_states;
            d["rows_generated"] = r.rows_generated;
            d["max_rows_live"] = r.max_rows_live;
            d["max_histories_per_state"] = r.max_histories_per_state;
            return d;
        });
    }

    double exploit(const Array& p) {
        const double* pd = data(p);
        return with([&](auto& e) { return e.arrays ? e.arrays->exploit(pd) : e.procedural.exploit(pd); });
    }

private:
    std::string name_;
    AnyEngine engine_;
};

using Bool = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;

std::vector<double> flat(const py::dict& w, const char* key) {
    const auto a = w[key].cast<Doubles>();
    return std::vector<double>(a.data(), a.data() + a.size());
}

ext::inference::Dense dense(const py::dict& w, const std::string& name) {
    const auto a = w[(name + ".weight").c_str()].cast<Doubles>();
    if (a.ndim() != 2) throw std::invalid_argument(name + ".weight must be 2-d");
    return {static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1)),
            std::vector<double>(a.data(), a.data() + a.size()), flat(w, (name + ".bias").c_str())};
}

class NativeNNUE {
public:
    NativeNNUE(const py::dict& w, const Index& indices, const Index& offsets, const Index& parent, const Index& depth,
               int types, int actions, bool joint_input, bool independent) {
        const auto t = w["transform.weight"].cast<Doubles>();
        nnue_ = std::make_unique<ext::inference::Nnue>(
            static_cast<std::size_t>(t.shape(0)), static_cast<std::size_t>(t.shape(1)), flat(w, "transform.weight"),
            flat(w, "transform_bias"), dense(w, "shared"), dense(w, "strategic"), dense(w, "value"), dense(w, "policy"),
            types, actions, joint_input, independent, std::span(indices.data(), indices.size()),
            std::span(offsets.data(), offsets.size()), std::span(parent.data(), parent.size()),
            std::span(depth.data(), depth.size()));
        types_ = types;
        actions_ = actions;
        states_ = parent.size();
        acc_ = static_cast<std::size_t>(t.shape(1));
    }
    Doubles accumulators() const {
        Doubles out({static_cast<py::ssize_t>(states_), py::ssize_t{2}, static_cast<py::ssize_t>(acc_)});
        std::copy(nnue_->accumulators().begin(), nnue_->accumulators().end(), out.mutable_data());
        return out;
    }
    // obs [n]; ranges [n, 2, T]; compat [n, T, T] or (c0 [n, T], c1 [n, T]); type_mask [n, 2, T]; legal [n, A]
    py::tuple forward(const Index& obs, const Doubles& ranges, const py::object& compat, const Bool& mask,
                      const Bool& legal) {
        const auto n = static_cast<std::size_t>(obs.size());
        const auto T = static_cast<std::size_t>(types_), A = static_cast<std::size_t>(actions_);
        if (static_cast<std::size_t>(ranges.size()) != n * 2 * T || static_cast<std::size_t>(mask.size()) != n * 2 * T ||
            static_cast<std::size_t>(legal.size()) != n * A)
            throw std::invalid_argument("forward shapes");
        Doubles joint, c0, c1;
        const bool factored = py::isinstance<py::tuple>(compat);
        if (factored) {
            const auto t = compat.cast<py::tuple>();
            c0 = t[0].cast<Doubles>();
            c1 = t[1].cast<Doubles>();
        } else {
            joint = compat.cast<Doubles>();
        }
        Doubles values({static_cast<py::ssize_t>(n), py::ssize_t{2}, static_cast<py::ssize_t>(T)});
        Doubles policy({static_cast<py::ssize_t>(n), py::ssize_t{2}, static_cast<py::ssize_t>(T), static_cast<py::ssize_t>(A)});
        std::vector<std::uint8_t> m(mask.size()), l(legal.size());
        std::copy(mask.data(), mask.data() + mask.size(), m.begin());
        std::copy(legal.data(), legal.data() + legal.size(), l.begin());
        {
            py::gil_scoped_release release;
            for (std::size_t k = 0; k < n; ++k)
                nnue_->forward(static_cast<std::size_t>(obs.data()[k]), ranges.data() + k * 2 * T,
                               factored ? nullptr : joint.data() + k * T * T, factored ? c0.data() + k * T : nullptr,
                               factored ? c1.data() + k * T : nullptr, m.data() + k * 2 * T, l.data() + k * A,
                               values.mutable_data() + k * 2 * T, policy.mutable_data() + k * 2 * T * A);
        }
        return py::make_tuple(values, policy);
    }
    std::uint64_t updates() const { return nnue_->updates(); }
    std::size_t parameter_bytes() const { return nnue_->parameter_bytes(); }
    std::size_t workspace_bytes() const { return nnue_->workspace_bytes(); }

private:
    std::unique_ptr<ext::inference::Nnue> nnue_;
    int types_ = 0, actions_ = 0;
    std::size_t states_ = 0, acc_ = 0;
};

}  // namespace

PYBIND11_MODULE(negamix_ext_cpp, m) {
    m.doc() = "Negamix engine extension: LP13 and Mia turn rules on the pinned core (78c19ed)";
    m.attr("extension_version") = NEGAMIX_EXT_VERSION;
    py::class_<Game>(m, "Game")
        .def(py::init<const std::string&, const std::string&>(), py::arg("name"), py::arg("topology") = "procedural")
        .def("info", &Game::info)
        .def("seat_values", &Game::seat_values, py::arg("policy"), py::arg("seat"))
        .def("brute_counterfactual_values", &Game::brute_counterfactual_values, py::arg("policy"), py::arg("seat"))
        .def("advance", &Game::advance, py::arg("current").noconvert(), py::arg("regret").noconvert(),
             py::arg("average").noconvert(), py::arg("innovation").noconvert(), py::arg("start"), py::arg("end"),
             py::arg("schedule") = "pdcfr+")
        .def("best_responses", &Game::best_responses, py::arg("policy"))
        .def("exploit", &Game::exploit, py::arg("policy"))
        .def("streaming_check", &Game::streaming_check, py::arg("horizon"), py::arg("observation"), py::arg("range0"),
             py::arg("range1"), py::arg("policy"), py::arg("method") = "replay");
    m.def(
        "mia_turn",
        [](int previous, int throws, const Array& continuation, const std::string& topology) {
            if (continuation.ndim() != 2) throw std::invalid_argument("continuation must be (throws, claims)");
            std::vector<double> c(continuation.data(), continuation.data() + continuation.size());
            ext::games::MiaTurn rules(previous, throws, std::move(c));
            if (continuation.shape(0) != throws || continuation.shape(1) != rules.claims())
                throw std::invalid_argument("continuation must be (throws, claims)");
            return Game(std::make_unique<Engine<ext::games::MiaTurn>>(std::move(rules), topology == "materialized"),
                        "mia-turn");
        },
        py::arg("previous"), py::arg("throws"), py::arg("continuation"), py::arg("topology") = "materialized");
    py::class_<NativeNNUE>(m, "NativeNNUE")
        .def(py::init<const py::dict&, const Index&, const Index&, const Index&, const Index&, int, int, bool, bool>(),
             py::arg("weights"), py::arg("indices"), py::arg("offsets"), py::arg("parent"), py::arg("depth"),
             py::arg("types"), py::arg("actions"), py::arg("joint_input"), py::arg("independent"))
        .def("accumulators", &NativeNNUE::accumulators)
        .def("forward", &NativeNNUE::forward, py::arg("obs"), py::arg("ranges"), py::arg("compat"), py::arg("type_mask"),
             py::arg("legal"))
        .def_property_readonly("updates", &NativeNNUE::updates)
        .def_property_readonly("parameter_bytes", &NativeNNUE::parameter_bytes)
        .def_property_readonly("workspace_bytes", &NativeNNUE::workspace_bytes);
    m.attr("games") = py::make_tuple("lp13", "lp3-ranks", "leduc", "mia_turn(previous, throws, continuation)");
}
