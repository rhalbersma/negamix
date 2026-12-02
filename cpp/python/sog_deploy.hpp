// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "negamix/sog_leduc.hpp"

namespace negamix::python {
namespace py = pybind11;

inline void bind_sog_deploy(py::module_& module) {
    py::class_<LeducSoG>(module, "LeducSoG")
        .def(py::init<>())
        .def_property_readonly("observations", &LeducSoG::observations)
        .def("evaluate", [](const LeducSoG& solver, LeducNNUE& network, int budget,
                            const LeducSoG::Seeds& seeds, bool record) {
            auto out = solver.evaluate(network, budget, seeds, record);
            py::array_t<double> policy({static_cast<py::ssize_t>(solver.rows()), py::ssize_t(3)});
            std::copy(out.policy.begin(), out.policy.end(), policy.mutable_data());
            const auto& w = out.work;
            py::dict work;
            work["history_visits"] = w.history_visits;
            work["boundary_queries"] = w.boundary_queries;
            work["expansion_visits"] = w.expansion_visits;
            work["resolves"] = w.resolves;
            work["action_updates"] = w.action_updates;
            work["backup_passes"] = w.backup_passes;
            work["inference_queries"] = w.inference_queries;
            py::list trace;
            for (const auto& t : out.trace)
                trace.append(py::make_tuple(t.hero, t.observation, t.paths, t.reach, t.cap, t.expansions));
            return py::make_tuple(policy, work, trace);
        }, py::arg("network"), py::arg("simulations"), py::arg("seeds"), py::arg("record") = false);
}

} // namespace negamix::python
