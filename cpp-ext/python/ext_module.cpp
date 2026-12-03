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
                               std::unique_ptr<Engine<ext::games::MiaTurn>>>;

AnyEngine make(const std::string& name, bool materialized) {
    if (name == "lp13") return std::make_unique<Engine<ext::games::LeducRanks<13>>>(ext::games::LeducRanks<13>(), materialized);
    if (name == "lp3-ranks") return std::make_unique<Engine<ext::games::LeducRanks<3>>>(ext::games::LeducRanks<3>(), materialized);
    if (name == "leduc") return std::make_unique<Engine<games::Leduc>>(games::Leduc(), materialized);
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

    double exploit(const Array& p) {
        const double* pd = data(p);
        return with([&](auto& e) { return e.arrays ? e.arrays->exploit(pd) : e.procedural.exploit(pd); });
    }

private:
    std::string name_;
    AnyEngine engine_;
};

}  // namespace

PYBIND11_MODULE(negamix_ext_cpp, m) {
    m.doc() = "Negamix engine extension: LP13 and Mia turn rules on the pinned core (78c19ed)";
    py::class_<Game>(m, "Game")
        .def(py::init<const std::string&, const std::string&>(), py::arg("name"), py::arg("topology") = "procedural")
        .def("info", &Game::info)
        .def("seat_values", &Game::seat_values, py::arg("policy"), py::arg("seat"))
        .def("brute_counterfactual_values", &Game::brute_counterfactual_values, py::arg("policy"), py::arg("seat"))
        .def("advance", &Game::advance, py::arg("current").noconvert(), py::arg("regret").noconvert(),
             py::arg("average").noconvert(), py::arg("innovation").noconvert(), py::arg("start"), py::arg("end"),
             py::arg("schedule") = "pdcfr+")
        .def("best_responses", &Game::best_responses, py::arg("policy"))
        .def("exploit", &Game::exploit, py::arg("policy"));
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
    m.attr("games") = py::make_tuple("lp13", "lp3-ranks", "leduc", "mia_turn(previous, throws, continuation)");
}
