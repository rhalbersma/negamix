// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <memory>
#include <string>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "negamix/nnue_leduc.hpp"

namespace negamix::python {
namespace py = pybind11;

inline std::unique_ptr<LeducNNUE> load_nnue(const py::dict& state, const py::list& observations, double scale) {
    auto weights = std::make_unique<LeducNNUE::Weights>();
    auto read = [&](const char* key, auto& destination) {
        const auto array = state[key].cast<py::array_t<double, py::array::c_style>>();
        if (array.size() != static_cast<py::ssize_t>(destination.size()))
            throw py::value_error(std::string("wrong NNUE parameter size: ") + key);
        std::copy_n(array.data(), destination.size(), destination.data());
    };
    const auto embedding = state["transform.weight"].cast<py::array_t<double, py::array::c_style>>();
    weights->transform.assign(embedding.data(), embedding.data() + embedding.size());
    read("transform_bias", weights->transform_bias);
    read("shared.weight", weights->shared);
    read("shared.bias", weights->shared_bias);
    read("strategic.weight", weights->strategic);
    read("strategic.bias", weights->strategic_bias);
    read("value.weight", weights->value);
    read("value.bias", weights->value_bias);
    read("policy.weight", weights->policy);
    read("policy.bias", weights->policy_bias);
    read("belief.weight", weights->belief);
    read("belief.bias", weights->belief_bias);
    std::vector<LeducNNUE::PublicInput> inputs;
    inputs.reserve(observations.size());
    for (const auto& item : observations) {
        auto tup = item.cast<py::tuple>();
        if (tup.size() != 6) throw py::value_error("invalid public NNUE observation");
        using Changes = std::array<std::vector<int>, 2>;
        inputs.push_back({tup[0].cast<int>(), tup[1].cast<int>(), tup[2].cast<int>(),
                          tup[3].cast<Changes>(), tup[4].cast<Changes>(), tup[5].cast<std::array<double, 9>>()});
    }
    return std::make_unique<LeducNNUE>(std::move(*weights), std::move(inputs), scale);
}

inline void bind_sog_nnue(py::module_& module) {
    py::class_<LeducNNUE>(module, "LeducNNUE")
        .def(py::init(&load_nnue))
        .def("belief_factors", &LeducNNUE::belief_factors)
        .def_property_readonly("cache_fills", &LeducNNUE::cache_fills)
        .def("infer_batch", [](LeducNNUE& network,
                              const py::array_t<std::int64_t, py::array::c_style>& obs,
                              const py::array_t<double, py::array::c_style>& ranges, bool learned) {
            const auto n = obs.size();
            if (obs.ndim() != 1 || ranges.ndim() != 3 || ranges.shape(0) != n ||
                ranges.shape(1) != 2 || ranges.shape(2) != 3)
                throw py::value_error("expected public observations and [N, 2, 3] exact ranges");
            using dim = py::ssize_t;
            py::array_t<double> values({n, dim(2), dim(3)}), policy({n, dim(3), dim(3)});
            auto* val = values.mutable_data();
            auto* pol = policy.mutable_data();
            const auto* ids = obs.data();
            const auto* factors = ranges.data();
            for (dim i = 0; i < n; ++i) {
                LeducNNUE::Ranges r;
                std::copy_n(factors + i * 6, 6, r.data());
                const auto out = network.infer(static_cast<std::size_t>(ids[i]), r, learned ?
                    LeducNNUE::Belief::learned : LeducNNUE::Belief::exact);
                std::copy(out.values.begin(), out.values.end(), val + i * 6);
                std::copy(out.policy.begin(), out.policy.end(), pol + i * 9);
            }
            return py::make_tuple(values, policy);
        }, py::arg("observations"), py::arg("ranges"), py::arg("learned") = false);
}
}  // namespace negamix::python
