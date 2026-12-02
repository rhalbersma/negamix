// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <algorithm>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "negamix/games/leduc.hpp"
#include "negamix/public_frontier.hpp"
#include "negamix/sog_steps.hpp"

namespace negamix::python {
namespace py = pybind11;
using LeducRules = games::Leduc;

class LeducFrontier {
    using Game = ImplicitGame<LeducRules>;
    using Ctx = Game::Ctx;
    template<class T> using Array = py::array_t<T, py::array::c_style>;
    struct Boundary {
        const bool* active;
        const double* messages = nullptr;

        bool stops(const Game& game, const Ctx& ctx) const {
            const int actor = LeducRules::actor(ctx.state);
            return actor == terminal_actor || (actor >= 0 && !active[game.observation(ctx)]);
        }

        SeatPair values(const Game& game, const Ctx& ctx) const {
            if (LeducRules::actor(ctx.state) == terminal_actor) {
                const double v = TerminalPayoff::value(game, ctx);
                return {v, -v};
            }
            const auto o = game.observation(ctx);
            return {messages[o * 6 + ctx.state.cards[0]], messages[o * 6 + 3 + ctx.state.cards[1]]};
        }
    };

public:
    LeducFrontier() : game_(LeducRules{}) {}

    void set_roots(const std::vector<std::uint64_t>& paths) {
        if (paths.size() > LeducRules::max_edges) throw py::value_error("too many public entry histories");
        visited_ = 0;
        root_obs_ = -1;
        roots_.clear();
        for (auto path : paths) roots_.push_back(context(path));
        if (roots_.empty()) throw py::value_error("a public forest requires entry histories");
        root_obs_ = game_.observation(roots_.front());
        if (root_obs_ < 0 || std::any_of(roots_.begin(), roots_.end(), [&](const Ctx& root) {
            return LeducRules::actor(root.state) < 0 || game_.observation(root) != root_obs_;
        })) throw py::value_error("entry histories must share a decision observation");
    }

    py::tuple forward(Array<double> entry, Array<bool> active, Array<double> policy) {
        const auto n = game_.observations();
        const auto rows = static_cast<py::ssize_t>(game_.rows());
        shape(entry, {static_cast<py::ssize_t>(roots_.size()), 2});
        shape(active, {n});
        shape(policy, {rows, game_.width()});
        if (root_obs_ < 0 || !active.data()[root_obs_]) throw py::value_error("activate the public root");
        entry_ = std::move(entry);
        active_ = std::move(active);
        policy_ = std::move(policy);
        py::array_t<double> factors({n, 2, 3});
        py::array_t<bool> queried(n);
        auto* pairs = factors.mutable_data();
        auto* queries = queried.mutable_data();
        std::fill_n(pairs, n * 6, 0.);
        std::fill_n(queries, n, false);
        representatives_.assign(game_.rows(), -1.);
        visited_ = 0;
        Boundary boundary{active_.data()};
        PublicFrontier frontier(game_, boundary, policy_.data());
        auto observe = [&](const Ctx& ctx, SeatPair reach, int actor, int info, bool stop) {
            ++visited_;
            if (actor < 0) return;
            const auto o = game_.observation(ctx);
            if (!stop) representatives_[info] = reach[actor];
            if (stop || o == root_obs_) {
                queries[o] = true;
                pairs[o * 6 + ctx.state.cards[0]] = reach[0];
                pairs[o * 6 + 3 + ctx.state.cards[1]] = reach[1];
            }
        };
        {
            py::gil_scoped_release release;
            for (std::size_t k = 0; k < roots_.size(); ++k) frontier.forward(roots_[k], reach(k), observe);
        }
        return py::make_tuple(factors, queried);
    }

    py::tuple backward(Array<double> messages, int hero, double weight) const {
        shape(messages, {game_.observations(), 2, 3});
        if (visited_ == 0 || hero < 0 || hero > 1) throw py::value_error("invalid public backup");
        const auto rows = static_cast<py::ssize_t>(game_.rows());
        const auto width = static_cast<py::ssize_t>(game_.width());
        const auto count = static_cast<py::ssize_t>(roots_.size());
        py::array_t<double> q({rows, width}), mass(rows), root_values(py::array::ShapeContainer{py::ssize_t(2), count});
        std::span<double> actions(q.mutable_data(), q.size()), masses(mass.mutable_data(), mass.size());
        std::fill(actions.begin(), actions.end(), 0.);
        std::fill(masses.begin(), masses.end(), 0.);
        auto* entry_values = root_values.mutable_data();
        Boundary boundary{active_.data(), messages.data()};
        PublicFrontier frontier(game_, boundary, policy_.data());
        std::vector<std::pair<std::uint64_t, double>> terms;
        if (weight != 0.) terms.reserve(visited_);
        auto observe = [&](const Ctx& ctx, SeatPair reach, int actor, SeatPair values) {
            if (weight != 0. && actor >= 0)
                terms.emplace_back(ctx.path, weight * ctx.chance * reach[hero] * values[1 - hero]);
        };
        {
            py::gil_scoped_release release;
            for (std::size_t k = roots_.size(); k-- > 0;) {
                const auto v = frontier.backward(roots_[k], reach(k), actions, masses, observe);
                entry_values[k] = v[0];
                entry_values[roots_.size() + k] = v[1];
            }
        }
        return py::make_tuple(q, mass, representatives_, root_values, terms, visited_);
    }

    // Keep the SoG weighted-average recurrence (rather than the exhaustive
    // optimizer's normalized accumulator). Only rows present on this pass update.
    int advance(int seat, double retain, double forecast, double weight, Array<double> q,
                Array<double> policy, Array<double> regret, Array<double> average) const {
        const auto rows = static_cast<py::ssize_t>(game_.rows());
        const auto width = static_cast<py::ssize_t>(game_.width());
        for (const auto& a : {q, policy, regret, average}) shape(a, {rows, width});
        if (visited_ == 0 || seat < 0 || seat > 1) throw py::value_error("invalid public optimizer phase");
        auto* p = policy.mutable_data();
        auto* r = regret.mutable_data();
        auto* av = average.mutable_data();
        const auto* value = q.data();
        return sog_advance(game_, representatives_, seat, retain, forecast, weight, value, p, r, av);
    }

    std::pair<int, int> grow(const py::function& random, Array<double> entry, Array<bool> active,
                             Array<double> policy, Array<double> prior, Array<double> q,
                             Array<double> mass, Array<double> visits, double exploration) const {
        const auto rows = static_cast<py::ssize_t>(game_.rows());
        const auto width = static_cast<py::ssize_t>(game_.width());
        shape(entry, {static_cast<py::ssize_t>(roots_.size()), 2});
        shape(active, {game_.observations()});
        shape(mass, {rows});
        for (const auto& a : {policy, prior, q, visits}) shape(a, {rows, width});
        if (roots_.empty()) throw py::value_error("prepare public roots before growing");
        auto* flags = active.mutable_data();
        auto* counts = visits.mutable_data();
        const auto* p = policy.data();
        const auto* u = prior.data();
        const auto* values = q.data();
        const auto* m = mass.data();
        auto draw = [&]() { return random().cast<double>(); };
        return sog_grow(game_, std::span<const Ctx>(roots_),
                        [&](std::size_t k, int seat) { return entry.data()[2*k + seat]; },
                        flags, p, u, values, m, counts, exploration, draw);
    }


private:
    template<class T> static void shape(const Array<T>& array, std::initializer_list<py::ssize_t> dimensions) {
        if (array.ndim() != static_cast<py::ssize_t>(dimensions.size()) ||
            !std::equal(dimensions.begin(), dimensions.end(), array.shape()))
            throw py::value_error("invalid public frontier array shape");
    }

    SeatPair reach(std::size_t k) const {
        return {entry_.data()[k * 2], entry_.data()[k * 2 + 1]};
    }

    Ctx context(std::uint64_t path) const {
        const auto radix = game_.rules().path_radix();
        std::vector<int> slots;
        for (; path != 0; path /= radix) {
            const int a = static_cast<int>(path % radix) - 1;
            if (a < 0) throw py::value_error("invalid history coordinate");
            slots.push_back(a);
        }
        auto ctx = game_.root();
        for (auto it = slots.rbegin(); it != slots.rend(); ++it) {
            EdgeBuffer<LeducRules> edges;
            game_.expand(ctx, edges);
            if (static_cast<std::size_t>(*it) >= edges.size()) throw py::value_error("invalid history coordinate");
            const int actor = LeducRules::actor(ctx.state);
            ctx = game_.child(ctx, *it, edges[*it], actor, actor >= 0 ? game_.info(ctx) : -1);
        }
        return ctx;
    }

    Game game_;
    std::vector<Ctx> roots_;
    std::int32_t root_obs_ = -1;
    Array<double> entry_, policy_;
    Array<bool> active_;
    std::vector<double> representatives_;
    std::size_t visited_ = 0;
};

inline void bind_sog_frontier(py::module_& module) {
    py::class_<LeducFrontier>(module, "LeducFrontier")
        .def(py::init<>())
        .def("set_roots", &LeducFrontier::set_roots)
        .def("forward", &LeducFrontier::forward)
        .def("backward", &LeducFrontier::backward)
        .def("advance", &LeducFrontier::advance)
        .def("grow", &LeducFrontier::grow);
}
}  // namespace negamix::python
