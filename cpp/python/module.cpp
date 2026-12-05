// SPDX-License-Identifier: BSL-1.0
// Thin pybind11 boundary: bulk contiguous NumPy arrays in and out, no Python callbacks and no
// Python object construction inside traversals (the GIL is released around them).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <string>
#include <variant>

#include "negamix/negamix.hpp"
#include "negamix/retained_optimizer.hpp"

namespace py = pybind11;
using namespace negamix;

namespace {

using Array = py::array_t<double, py::array::c_style>;
using Int64 = py::array_t<std::int64_t, py::array::c_style>;

template <GameRules R>
struct Engine {
    explicit Engine(R rules, bool materialized) : game(std::move(rules)), procedural(game) {
        if (materialized) arrays.emplace(game);
    }
    ImplicitGame<R> game;
    Procedural<R> procedural;
    std::optional<Materialized<R>> arrays;
    std::optional<PublicBeliefs<R>> beliefs;
    std::vector<DecisionRecord> records;

    PublicBeliefs<R>& public_beliefs() {
        if (!beliefs) {
            beliefs.emplace(game);
            if (arrays) records = beliefs->decision_records();
        }
        return *beliefs;
    }
};

using AnyEngine = std::variant<std::unique_ptr<Engine<games::Matrix>>, std::unique_ptr<Engine<games::Kuhn>>,
                               std::unique_ptr<Engine<games::Leduc>>, std::unique_ptr<Engine<games::LD6>>>;

double* mutable_data(Array& a, std::size_t rows, std::size_t width, const char* what) {
    if (a.ndim() != 2 || static_cast<std::size_t>(a.shape(0)) != rows || static_cast<std::size_t>(a.shape(1)) != width)
        throw std::invalid_argument(std::string(what) + " must have shape (rows, width)");
    if (!a.writeable()) throw std::invalid_argument(std::string(what) + " must be writeable");
    return a.mutable_data();
}

template <class T>
py::array_t<T> to_numpy(const std::vector<T>& v, std::vector<py::ssize_t> shape) {
    py::array_t<T> out(shape);
    std::copy(v.begin(), v.end(), out.mutable_data());
    return out;
}

py::array_t<bool> to_bool(const std::vector<std::uint8_t>& v, std::vector<py::ssize_t> shape) {
    py::array_t<bool> out(shape);
    bool* d = out.mutable_data();
    for (std::size_t k = 0; k < v.size(); ++k) d[k] = v[k] != 0;
    return out;
}

class Game {
public:
    Game(const std::string& name, const std::string& topology) : name_(name), topology_(topology) {
        if (topology != "procedural" && topology != "materialized")
            throw std::invalid_argument("topology must be 'procedural' or 'materialized'");
        const bool materialized = topology == "materialized";
        engine_ = std::visit(
            [&](auto&& rules) -> AnyEngine {
                using R = std::decay_t<decltype(rules)>;
                return std::make_unique<Engine<R>>(std::move(rules), materialized);
            },
            rules_named(name));
    }

    template <class F>
    decltype(auto) with(F&& f) {
        return std::visit([&](auto& e) -> decltype(auto) { return f(*e); }, engine_);
    }

    std::size_t rows() { return with([](auto& e) { return e.game.rows(); }); }
    std::size_t width() { return with([](auto& e) { return static_cast<std::size_t>(e.game.width()); }); }

    const double* policy_data(const Array& p) {
        if (p.ndim() != 2 || static_cast<std::size_t>(p.shape(0)) != rows() ||
            static_cast<std::size_t>(p.shape(1)) != width())
            throw std::invalid_argument("policy must have shape (rows, width)");
        return p.data();
    }

    void advance(Array current, Array regret, Array average, Array innovation, std::int64_t start, std::int64_t end,
                 const std::string& schedule, std::int64_t regret_clock, std::int64_t average_clock) {
        const std::size_t n = rows(), w = width();
        const StrategyView view{mutable_data(current, n, w, "current"), mutable_data(regret, n, w, "regret"),
                                mutable_data(average, n, w, "average"), mutable_data(innovation, n, w, "innovation"),
                                n, w};
        const AnySchedule sched = schedule_named(schedule);
        py::gil_scoped_release release;
        with([&](auto& e) {
            std::visit(
                [&](const auto& s) {
                    if (e.arrays) e.arrays->advance(view, s, start, end, regret_clock, average_clock);
                    else e.procedural.advance(view, s, start, end, regret_clock, average_clock);
                },
                sched);
        });
    }

    std::size_t advance_guarded(Array current, Array regret, Array average, Array innovation,
                                std::int64_t rounds, PredictionBudget& budget, const std::string& schedule) {
        if (schedule != "b-pdcfr+" && schedule != "bh-pdcfr+")
            throw std::invalid_argument("guarded schedule must be b-pdcfr+ or bh-pdcfr+");
        const auto n = rows(), w = width();
        const StrategyView view{mutable_data(current, n, w, "current"), mutable_data(regret, n, w, "regret"),
                                mutable_data(average, n, w, "average"), mutable_data(innovation, n, w, "innovation"),
                                n, w};
        PredictionScratch scratch;
        {
            py::gil_scoped_release release;
            with([&](auto& e) {
                if (e.arrays)
                    advance_safeguarded(*e.arrays, view, rounds, schedule == "bh-pdcfr+", budget, scratch);
                else
                    advance_safeguarded(e.procedural, view, rounds, schedule == "bh-pdcfr+", budget, scratch);
            });
        }
        return scratch.bytes();
    }

    // Retained-regret (S10d'.1) counterparts of advance / advance_guarded: `regret` holds the signed
    // R~; every other array, the clocks and the budget have the control's meaning.
    void advance_retained(Array current, Array regret, Array average, Array innovation, std::int64_t start,
                          std::int64_t end, const std::string& schedule, std::int64_t regret_clock,
                          std::int64_t average_clock, double nu) {
        const std::size_t n = rows(), w = width();
        const RetainedView view{{mutable_data(current, n, w, "current"), mutable_data(regret, n, w, "regret"),
                                 mutable_data(average, n, w, "average"), mutable_data(innovation, n, w, "innovation"),
                                 n, w},
                                {nu}};
        const AnySchedule sched = schedule_named(schedule);
        if (std::holds_alternative<Dcfr>(sched)) throw std::invalid_argument("retention applies to clipped schedules only");
        py::gil_scoped_release release;
        with([&](auto& e) {
            std::visit(
                [&](const auto& s) {
                    if constexpr (Retainable<std::decay_t<decltype(s)>::kind>) {
                        if (e.arrays) negamix::advance_retained(*e.arrays, view, s, start, end, regret_clock, average_clock);
                        else negamix::advance_retained(e.procedural, view, s, start, end, regret_clock, average_clock);
                    }
                },
                sched);
        });
    }

    std::size_t advance_guarded_retained(Array current, Array regret, Array average, Array innovation,
                                         std::int64_t rounds, PredictionBudget& budget, const std::string& schedule,
                                         double nu) {
        if (schedule != "b-pdcfr+" && schedule != "bh-pdcfr+")
            throw std::invalid_argument("guarded schedule must be b-pdcfr+ or bh-pdcfr+");
        const auto n = rows(), w = width();
        const RetainedView view{{mutable_data(current, n, w, "current"), mutable_data(regret, n, w, "regret"),
                                 mutable_data(average, n, w, "average"), mutable_data(innovation, n, w, "innovation"),
                                 n, w},
                                {nu}};
        RetainedPredictionScratch scratch;
        {
            py::gil_scoped_release release;
            with([&](auto& e) {
                if (e.arrays)
                    advance_safeguarded_retained(*e.arrays, view, rounds, schedule == "bh-pdcfr+", budget, scratch);
                else
                    advance_safeguarded_retained(e.procedural, view, rounds, schedule == "bh-pdcfr+", budget, scratch);
            });
        }
        return scratch.bytes();
    }

    // One seat update of round t, returning (root value, q, weighted) for observers.
    py::tuple seat_step(Array current, Array regret, Array average, Array innovation, std::int64_t t, int seat,
                        const std::string& schedule) {
        const std::size_t n = rows(), w = width();
        const StrategyView view{mutable_data(current, n, w, "current"), mutable_data(regret, n, w, "regret"),
                                mutable_data(average, n, w, "average"), mutable_data(innovation, n, w, "innovation"),
                                n, w};
        const AnySchedule sched = schedule_named(schedule);
        Array q({n, w}), weighted({n, w});
        double root = 0.;
        with([&](auto& e) {
            std::visit(
                [&](const auto& s) {
                    Workspace* work;
                    if (e.arrays) {
                        e.arrays->forward(view.current);
                        root = e.arrays->evaluate(view.current, seat);
                        e.arrays->realization(view.current);
                        work = &e.arrays->workspace();
                    } else {
                        root = e.procedural.seat_values(view.current, seat);
                        e.procedural.realization(view.current);
                        work = &e.procedural.workspace();
                    }
                    std::copy(work->q.begin(), work->q.end(), q.mutable_data());
                    std::copy(work->weighted.begin(), work->weighted.end(), weighted.mutable_data());
                    apply_seat(view, work->q.data(), work->weighted.data(), e.game.counts(), e.game.seats(), seat, s, t,
                               t);
                },
                sched);
        });
        return py::make_tuple(root, q, weighted);
    }

    Array best_responses(const Array& p) {
        const double* data = policy_data(p);
        std::array<double, 2> v;
        {
            py::gil_scoped_release release;
            v = with([&](auto& e) { return e.arrays ? e.arrays->best_responses(data) : e.procedural.best_responses(data); });
        }
        Array out(2);
        out.mutable_data()[0] = v[0];
        out.mutable_data()[1] = v[1];
        return out;
    }

    double exploit(const Array& p) {
        const double* data = policy_data(p);
        py::gil_scoped_release release;
        return with([&](auto& e) { return e.arrays ? e.arrays->exploit(data) : e.procedural.exploit(data); });
    }

    Array policy(const Array& scores) {
        const double* data = policy_data(scores);
        Array out({rows(), width()});
        with([&](auto& e) { normalize_policy(data, out.mutable_data(), e.game.counts().data(), e.game.rows(), width()); });
        return out;
    }

    py::dict info() {
        return with([&](auto& e) {
            const auto& g = e.game;
            const std::size_t n = g.rows();
            Int64 groups({n, std::size_t{2}}), parents({n, std::size_t{2}});
            for (std::size_t i = 0; i < n; ++i) {
                groups.mutable_data()[2 * i] = g.groups()[i][0];
                groups.mutable_data()[2 * i + 1] = g.groups()[i][1];
                parents.mutable_data()[2 * i] = g.parents()[i].info;
                parents.mutable_data()[2 * i + 1] = g.parents()[i].action;
            }
            py::list paths;
            for (const auto& path : g.public_paths()) paths.append(py::tuple(py::cast(path)));
            py::dict d;
            d["groups"] = groups;
            d["parents"] = parents;
            d["counts"] = to_numpy(g.counts(), {static_cast<py::ssize_t>(n)});
            d["seats"] = to_numpy(g.seats(), {static_cast<py::ssize_t>(n)});
            d["occurrences"] = to_numpy(g.occurrences(), {static_cast<py::ssize_t>(n)});
            d["first_paths"] = to_numpy(g.first_paths(), {static_cast<py::ssize_t>(n)});
            d["width"] = g.width();
            d["channels"] = g.channels();
            d["observations"] = g.observations();
            d["paths"] = paths;
            d["histories"] = g.histories();
            d["edges"] = g.edges();
            d["decision_histories"] = g.decision_histories();
            d["terminal_histories"] = g.terminal_histories();
            d["max_depth"] = g.max_depth();
            d["public_nodes"] = g.public_nodes();
            d["representation_bytes"] = g.representation_bytes();
            d["topology_bytes"] = e.arrays ? e.arrays->arrays().bytes() : std::size_t{0};
            d["scratch_bytes"] = e.arrays ? e.arrays->scratch_bytes() : e.procedural.workspace().bytes();
            return d;
        });
    }

    // Materialized history arrays (for parity tests against generic_neural_tree.compile_tree).
    py::dict history_arrays() {
        return with([&](auto& e) {
            if (!e.arrays) throw std::logic_error("history arrays exist only for the materialized topology");
            const auto& t = e.arrays->arrays();
            const auto h = static_cast<py::ssize_t>(t.histories());
            py::dict d;
            std::vector<std::int64_t> children(t.children.begin(), t.children.end()), owners(t.owners.begin(), t.owners.end()),
                info(t.info.begin(), t.info.end()), reps(t.reps.begin(), t.reps.end()), seq(4 * t.histories());
            for (std::size_t k = 0; k < t.histories(); ++k)
                for (std::size_t s = 0; s < 2; ++s) {
                    seq[(s * t.histories() + k) * 2] = t.seq[2 * k + s].info;
                    seq[(s * t.histories() + k) * 2 + 1] = t.seq[2 * k + s].action;
                }
            d["children"] = to_numpy(children, {h, static_cast<py::ssize_t>(t.degree)});
            d["owners"] = to_numpy(owners, {h});
            d["info"] = to_numpy(info, {h});
            d["chance"] = to_numpy(t.chance, {h});
            d["payoff"] = to_numpy(t.payoff, {h});
            d["seq"] = to_numpy(seq, {2, h, 2});
            d["reps"] = to_numpy(reps, {static_cast<py::ssize_t>(t.reps.size())});
            return d;
        });
    }

    py::dict public_tables() {
        return with([&](auto& e) {
            auto& b = e.public_beliefs();
            const auto n = static_cast<py::ssize_t>(b.observations()), c = static_cast<py::ssize_t>(b.channels()),
                       w = static_cast<py::ssize_t>(b.width());
            py::dict d;
            d["seat"] = to_numpy(b.seat(), {n});
            d["legal"] = to_bool(b.legal(), {n, w});
            d["chance"] = to_numpy(b.chance(), {n, c, c});
            d["prior"] = to_numpy(b.prior(), {n, c, c});
            d["parent"] = to_numpy(b.parent(), {n, 2});
            d["depth"] = to_numpy(b.depth(), {n});
            d["type_prefix"] = to_numpy(b.type_prefix(), {n, 2, c});
            d["cfv_mask"] = to_bool(b.cfv_mask(), {n, 2, c, w + 1});
            d["scale"] = b.scale();
            d["channels"] = b.channels();
            d["ntypes"] = b.ntypes();
            d["factored"] = PublicBeliefs<typename std::decay_t<decltype(e.game)>::Rules>::model == BeliefModel::factored;
            d["matrix"] = PublicBeliefs<typename std::decay_t<decltype(e.game)>::Rules>::model == BeliefModel::matrix;
            if (!b.factor0().empty())
                d["chance_factors"] = py::make_tuple(to_numpy(b.factor0(), {n, c}), to_numpy(b.factor1(), {n, c}));
            d["bytes"] = b.bytes();
            return d;
        });
    }

    Array inputs(const Array& p) {
        const double* data = policy_data(p);
        return with([&](auto& e) {
            auto& b = e.public_beliefs();
            Array reach({b.observations(), std::size_t{2}, b.channels()});
            b.inputs(data, reach.mutable_data());
            return reach;
        });
    }

    const double* reach_data(const Array& reach, std::size_t n, std::size_t c) {
        if (reach.ndim() != 3 || static_cast<std::size_t>(reach.shape(0)) != n || reach.shape(1) != 2 ||
            static_cast<std::size_t>(reach.shape(2)) != c)
            throw std::invalid_argument("reach must have shape (observations, 2, channels)");
        return reach.data();
    }

    py::tuple posterior(const Array& reach) {
        return with([&](auto& e) {
            auto& b = e.public_beliefs();
            const std::size_t n = b.observations(), c = b.channels();
            Array joint({n, c * c}), total(n);
            b.posterior(reach_data(reach, n, c), joint.mutable_data(), total.mutable_data());
            return py::make_tuple(joint, total);
        });
    }

    py::tuple posterior_factors(const Array& reach) {
        return with([&](auto& e) {
            auto& b = e.public_beliefs();
            const std::size_t n = b.observations(), c = b.channels();
            Array b0({n, c}), b1({n, c});
            std::vector<std::uint8_t> possible(n);
            b.posterior_factors(reach_data(reach, n, c), b0.mutable_data(), b1.mutable_data(), possible.data());
            return py::make_tuple(b0, b1, to_bool(possible, {static_cast<py::ssize_t>(n)}));
        });
    }

    py::dict targets(const Array& p, std::optional<Array> reach) {
        const double* data = policy_data(p);
        return with([&](auto& e) {
            auto& b = e.public_beliefs();
            const std::size_t n = b.observations(), c = b.channels(), w = b.width();
            std::vector<double> own;
            const double* r;
            if (reach) {
                r = reach_data(*reach, n, c);
            } else {
                own.resize(n * 2 * c);
                b.inputs(data, own.data());
                r = own.data();
            }
            TargetArrays t;
            {
                py::gil_scoped_release release;
                t = e.arrays ? b.targets_materialized(*e.arrays, e.records, data, r) : b.targets_procedural(data, r);
            }
            const auto N = static_cast<py::ssize_t>(n), C = static_cast<py::ssize_t>(c), W = static_cast<py::ssize_t>(w);
            py::dict d;
            d["joint"] = t.joint.empty() ? py::object(py::none()) : py::object(to_numpy(t.joint, {N, C * C}));
            d["fallback"] = t.fallback.empty() ? py::object(py::none()) : py::object(to_numpy(t.fallback, {N, C * C}));
            d["reachable"] = to_bool(t.reachable, {N});
            d["weight"] = to_numpy(t.weight, {N});
            d["value"] = to_numpy(t.value, {N});
            d["cfv"] = to_numpy(t.cfv, {N, 2, C, W + 1});
            d["cfv_mask"] = to_bool(b.cfv_mask(), {N, 2, C, W + 1});
            d["conditional"] = to_numpy(t.conditional, {N, 2, C, W + 1});
            d["opponent_mass"] = to_numpy(t.opponent_mass, {N, 2, C});
            return d;
        });
    }

    const std::string& name() const { return name_; }
    const std::string& topology() const { return topology_; }

private:
    std::string name_, topology_;
    AnyEngine engine_;
};

}  // namespace

void bind_mia(py::module_& module);
void bind_retained(py::module_& module);

PYBIND11_MODULE(negamix_cpp, m) {
    bind_mia(m);
    bind_retained(m);
    m.doc() = "Negamix C++ strategic backend (procedural and materialized CFR, best response, belief targets)";
    py::class_<PredictionBudget>(m, "PredictionBudget")
        .def(py::init<>())
        .def_property_readonly("memory_bytes", [](const PredictionBudget&) { return sizeof(PredictionBudget); })
        .def("snapshot", [](const PredictionBudget& b) {
            return py::make_tuple(b.account, b.regret_clock, b.average_clock, b.accepted, b.mode);
        })
        .def_static("restore", [](double account, std::int64_t rt, std::int64_t at,
                                  std::array<std::uint64_t, 3> accepted, int mode) {
            if (!(account >= 0.) || !std::isfinite(account) || rt < 0 || at < 0 || mode < 0 || mode > 2)
                throw std::invalid_argument("invalid prediction budget checkpoint");
            std::uint64_t remaining = static_cast<std::uint64_t>(std::min(rt, at));
            for (auto count : accepted) {
                if (count > remaining) throw std::invalid_argument("prediction counters exceed clocks");
                remaining -= count;
            }
            if (mode == 0 && (account != 0. || std::any_of(accepted.begin(), accepted.end(),
                                                            [](auto count) { return count != 0; })))
                throw std::invalid_argument("unset prediction budget has an account or counters");
            return PredictionBudget{account, rt, at, accepted, mode};
        });
    py::class_<Game>(m, "Game")
        .def(py::init<const std::string&, const std::string&>(), py::arg("name"), py::arg("topology") = "procedural")
        .def_property_readonly("name", &Game::name)
        .def_property_readonly("topology", &Game::topology)
        .def("info", &Game::info)
        .def("history_arrays", &Game::history_arrays)
        .def("advance", &Game::advance, py::arg("current").noconvert(), py::arg("regret").noconvert(),
             py::arg("average").noconvert(), py::arg("innovation").noconvert(), py::arg("start"), py::arg("end"),
             py::arg("schedule") = "pdcfr+", py::arg("regret_clock") = 0, py::arg("average_clock") = 0)
        .def("advance_guarded", &Game::advance_guarded, py::arg("current").noconvert(), py::arg("regret").noconvert(),
             py::arg("average").noconvert(), py::arg("innovation").noconvert(), py::arg("rounds"),
             py::arg("budget"), py::arg("schedule") = "b-pdcfr+")
        .def("advance_retained", &Game::advance_retained, py::arg("current").noconvert(),
             py::arg("regret").noconvert(), py::arg("average").noconvert(), py::arg("innovation").noconvert(),
             py::arg("start"), py::arg("end"), py::arg("schedule") = "pdcfr+", py::arg("regret_clock") = 0,
             py::arg("average_clock") = 0, py::arg("nu") = 1.)
        .def("advance_guarded_retained", &Game::advance_guarded_retained, py::arg("current").noconvert(),
             py::arg("regret").noconvert(), py::arg("average").noconvert(), py::arg("innovation").noconvert(),
             py::arg("rounds"), py::arg("budget"), py::arg("schedule") = "b-pdcfr+", py::arg("nu") = 1.)
        .def("seat_step", &Game::seat_step, py::arg("current").noconvert(), py::arg("regret").noconvert(),
             py::arg("average").noconvert(), py::arg("innovation").noconvert(), py::arg("t"), py::arg("seat"),
             py::arg("schedule") = "pdcfr+")
        .def("best_responses", &Game::best_responses, py::arg("policy"))
        .def("exploit", &Game::exploit, py::arg("policy"))
        .def("policy", &Game::policy, py::arg("scores"))
        .def("public_tables", &Game::public_tables)
        .def("inputs", &Game::inputs, py::arg("policy"))
        .def("posterior", &Game::posterior, py::arg("reach"))
        .def("posterior_factors", &Game::posterior_factors, py::arg("reach"))
        .def("targets", &Game::targets, py::arg("policy"), py::arg("reach") = py::none());
    m.attr("games") = py::make_tuple("pennies", "rps", "perturbed", "kuhn", "kuhn13", "leduc", "ld6");
}
