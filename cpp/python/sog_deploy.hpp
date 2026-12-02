// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "negamix/sog_leduc.hpp"

namespace negamix::python {
namespace py = pybind11;

inline py::array_t<double> sog_policy(const LeducSoG& solver, const std::vector<double>& values) {
    py::array_t<double> policy({static_cast<py::ssize_t>(solver.rows()), py::ssize_t(3)});
    std::copy(values.begin(), values.end(), policy.mutable_data());
    return policy;
}

inline py::dict sog_work(const SoGWork& w) {
    py::dict work;
    work["history_visits"] = w.history_visits;
    work["boundary_queries"] = w.boundary_queries;
    work["expansion_visits"] = w.expansion_visits;
    work["resolves"] = w.resolves;
    work["action_updates"] = w.action_updates;
    work["backup_passes"] = w.backup_passes;
    work["inference_queries"] = w.inference_queries;
    work["root_belief_queries"] = w.root_belief_queries;
    work["extra_belief_bytes"] = w.extra_belief_bytes;
    work["belief_updates"] = w.belief_updates;
    work["belief_state_bytes"] = w.belief_state_bytes;
    work["factor_table_bytes"] = w.factor_table_bytes;
    work["support_table_bytes"] = w.support_table_bytes;
    return work;
}

using BeliefStep = std::pair<int, ActionLikelihood>;

template<class State>
inline BeliefFactors replay_path(const BeliefFactors& root, const std::vector<BeliefStep>& path) {
    State state(root);
    for (const auto& [seat, likelihood] : path) {
        if (seat != 0 && seat != 1) throw py::value_error("invalid path seat");
        state.update(seat, likelihood);
    }
    return state.decode();
}

inline void bind_sog_deploy(py::module_& module) {
    module.def("replay_policy_beliefs", [](const std::vector<std::pair<BeliefFactors, std::vector<BeliefStep>>>& paths,
                                          const std::string& context) {
        std::vector<BeliefFactors> out;
        out.reserve(paths.size());
        for (const auto& [root, path] : paths) {
            if (context == "E") out.push_back(replay_path<ExactPathBelief>(root, path));
            else if (context == "H") out.push_back(replay_path<FinePathBelief>(root, path));
            else if (context == "L") out.push_back(replay_path<CoarsePathBelief>(root, path));
            else throw py::value_error("expected E, H or L");
        }
        return out;
    });
    py::class_<LeducSoG>(module, "LeducSoG")
        .def(py::init<>())
        .def_property_readonly("observations", &LeducSoG::observations)
        .def("evaluate", [](const LeducSoG& solver, LeducNNUE& network, int budget,
                            const LeducSoG::Seeds& seeds, bool record, bool learned, const std::string& context) {
            using Input = LeducSoG::Input;
            Input source = learned ? Input::learned_both : Input::exact;
            if (context == "A") source = Input::exact;
            else if (context == "B") source = Input::propagated_root;
            else if (context == "C") source = Input::learned_inner;
            else if (context == "D") source = Input::learned_both;
            else if (context == "E") source = Input::exact_path;
            else if (context == "H") source = Input::fine_path;
            else if (context == "L") source = Input::coarse_path;
            else if (!context.empty()) throw py::value_error("expected belief context A, B, C, D, E, H or L");
            auto out = solver.evaluate(network, budget, seeds, record, source);
            py::list trace;
            for (const auto& t : out.trace)
                trace.append(py::make_tuple(t.hero, t.observation, t.paths, t.reach, t.cap, t.expansions));
            return py::make_tuple(sog_policy(solver, out.policy), sog_work(out.work), trace);
        }, py::arg("network"), py::arg("simulations"), py::arg("seeds"), py::arg("record") = false, py::arg("learned") = false, py::arg("context") = "")
        .def("resolve", [](const LeducSoG& solver, LeducNNUE& network, const std::vector<std::uint64_t>& paths,
                            const std::vector<SeatPair>& entry, std::optional<std::array<double, 3>> cap,
                            int hero, int budget, std::uint32_t seed, bool record) {
            auto out = solver.resolve(network, paths, entry, cap, hero, budget, seed, record);
            py::list reached;
            for (const auto& x : out.reached) reached.append(py::make_tuple(x.path, x.reach, x.cap_term));
            py::dict handoffs;
            for (const auto& child : out.handoffs)
                handoffs[py::int_(child.observation)] = py::make_tuple(child.entry, child.cap);
            return py::make_tuple(sog_policy(solver, out.policy), sog_work(out.work), reached, out.query, handoffs);
        }, py::arg("network"), py::arg("paths"), py::arg("entry"), py::arg("cap"), py::arg("hero"),
           py::arg("simulations"), py::arg("seed"), py::arg("record_query") = false);
}

} // namespace negamix::python
