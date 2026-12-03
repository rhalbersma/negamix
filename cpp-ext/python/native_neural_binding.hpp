// SPDX-License-Identifier: BSL-1.0
// Python construction of the native neural provider (extension 0.2.0), included by the generated extension search
// binding (cmake/patch_search_binding.py). `NativeNetwork(weights, chart)` builds the native NNUE and the chart the
// network was trained on; `Search.set_native_neural(net)` installs it as the search's neural provider, so a seat
// update runs reconstruction and inference natively with no Python call. `reconstruct(queries)` evaluates the same
// code path on explicit queries (parity tests).
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <string>
#include <vector>

#include <negamix_ext/inference/nnue.hpp>
#include <negamix_ext/search/native_neural.hpp>

#ifndef NEGAMIX_EXT_VERSION
#error "NEGAMIX_EXT_VERSION must be defined by the build (cpp-ext/CMakeLists.txt)"
#endif

namespace negamix::ext::binding {

namespace py = pybind11;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using Flags = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;

inline std::vector<double> doubles(const py::handle& x) {
    const auto a = x.cast<Doubles>();
    return {a.data(), a.data() + a.size()};
}
inline std::vector<std::int64_t> indices(const py::handle& x) {
    const auto a = x.cast<Index>();
    return {a.data(), a.data() + a.size()};
}
inline std::vector<std::uint8_t> flags(const py::handle& x) {
    const auto a = x.cast<Flags>();
    return {a.data(), a.data() + a.size()};
}
inline inference::Dense dense(const py::dict& w, const std::string& name) {
    const auto a = w[(name + ".weight").c_str()].cast<Doubles>();
    if (a.ndim() != 2) throw std::invalid_argument(name + ".weight must be 2-d");
    return {static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1)),
            std::vector<double>(a.data(), a.data() + a.size()), doubles(w[(name + ".bias").c_str()])};
}

class NativeNetwork {
public:
    // weights: the NegamixNNUE state dict (float64 arrays; the belief head is ignored). chart: dict with types,
    // actions, joint_input, independent, scale, feature_indices, feature_offsets, parent [N, 2], depth, seat,
    // type_mask [N, 2, T], legal [N, A], chance [N, T, T] (or factor0/factor1 [N, T]), optional prefix [N, 2, T],
    // row_obs, row_rank, counts.
    NativeNetwork(const py::dict& w, const py::dict& chart) {
        const int T = chart["types"].cast<int>(), A = chart["actions"].cast<int>();
        const bool joint = chart["joint_input"].cast<bool>(), independent = chart["independent"].cast<bool>();
        const auto t = w["transform.weight"].cast<Doubles>();
        const auto parent = chart["parent"].cast<Index>();
        if (parent.ndim() != 2 || parent.shape(1) != 2) throw std::invalid_argument("parent must be [N, 2]");
        const auto n = static_cast<std::size_t>(parent.shape(0));
        std::vector<std::int64_t> parent_obs(n), parent_action(n);
        for (std::size_t o = 0; o < n; ++o) {
            parent_obs[o] = parent.data()[2 * o];
            parent_action[o] = parent.data()[2 * o + 1];
        }
        const auto idx = indices(chart["feature_indices"]), off = indices(chart["feature_offsets"]);
        const auto depth = indices(chart["depth"]);
        auto net = std::make_shared<inference::Nnue>(
            static_cast<std::size_t>(t.shape(0)), static_cast<std::size_t>(t.shape(1)), doubles(w["transform.weight"]),
            doubles(w["transform_bias"]), dense(w, "shared"), dense(w, "strategic"), dense(w, "value"),
            dense(w, "policy"), T, A, joint, independent, std::span<const std::int64_t>(idx),
            std::span<const std::int64_t>(off), std::span<const std::int64_t>(parent_obs),
            std::span<const std::int64_t>(depth));
        search::Chart c;
        c.states = n;
        c.types = static_cast<std::size_t>(T);
        c.actions = static_cast<std::size_t>(A);
        c.parent_obs = std::move(parent_obs);
        c.parent_action = std::move(parent_action);
        c.seat = indices(chart["seat"]);
        c.depth = depth;
        c.type_mask = flags(chart["type_mask"]);
        c.legal = flags(chart["legal"]);
        c.independent = independent;
        if (independent) {
            c.factor0 = doubles(chart["factor0"]);
            c.factor1 = doubles(chart["factor1"]);
        } else {
            c.chance = doubles(chart["chance"]);
        }
        if (chart.contains("prefix") && !chart["prefix"].is_none()) c.prefix = indices(chart["prefix"]);
        c.row_obs = indices(chart["row_obs"]);
        c.row_rank = indices(chart["row_rank"]);
        c.counts = indices(chart["counts"]);
        c.scale = chart["scale"].cast<double>();
        net_ = net;
        reconstructor_ = std::make_shared<search::NativeReconstructor>(std::move(net), std::move(c));
    }

    std::shared_ptr<search::NativeReconstructor> reconstructor() const { return reconstructor_; }

    // queries: list of dicts {observation, range0, range1, channels0, channels1, rows}; returns, per query,
    // (policy [rows, A], values0 [types0], values1 [types1]) from the same native code path the search uses.
    py::list reconstruct(const py::list& queries) {
        const std::size_t A = reconstructor_->chart().actions;
        std::vector<search::BoundaryLayout> layout;
        std::vector<std::vector<double>> r0, r1, pol, v0, v1;
        for (const auto& item : queries) {
            const auto d = item.cast<py::dict>();
            search::BoundaryLayout b;
            b.observation = d["observation"].cast<std::int32_t>();
            for (int s = 0; s < 2; ++s) {
                const auto ch = indices(d[s == 0 ? "channels0" : "channels1"]);
                b.channels[s].assign(ch.begin(), ch.end());
            }
            const auto rows = indices(d["rows"]);
            b.rows.assign(rows.begin(), rows.end());
            r0.push_back(doubles(d["range0"]));
            r1.push_back(doubles(d["range1"]));
            if (r0.back().size() != b.channels[0].size() || r1.back().size() != b.channels[1].size())
                throw std::invalid_argument("range and channel lengths differ");
            pol.emplace_back(b.rows.size() * A);
            v0.emplace_back(b.channels[0].size());
            v1.emplace_back(b.channels[1].size());
            layout.push_back(std::move(b));
        }
        std::vector<negamix::search::NeuralQuery> q;
        for (std::size_t k = 0; k < layout.size(); ++k)
            q.push_back(negamix::search::NeuralQuery{static_cast<std::int32_t>(k), {r0[k].data(), r1[k].data()}, pol[k].data(),
                                    {v0[k].data(), v1[k].data()}});
        reconstructor_->reconstruct(layout, q, A);
        py::list out;
        for (std::size_t k = 0; k < layout.size(); ++k) {
            Doubles p({static_cast<py::ssize_t>(layout[k].rows.size()), static_cast<py::ssize_t>(A)});
            std::copy(pol[k].begin(), pol[k].end(), p.mutable_data());
            Doubles a(static_cast<py::ssize_t>(v0[k].size())), b(static_cast<py::ssize_t>(v1[k].size()));
            std::copy(v0[k].begin(), v0[k].end(), a.mutable_data());
            std::copy(v1[k].begin(), v1[k].end(), b.mutable_data());
            out.append(py::make_tuple(p, a, b));
        }
        return out;
    }

    py::dict counters() const {
        const auto& c = reconstructor_->counters();
        py::dict d;
        d["calls"] = c.calls;
        d["queries"] = c.queries;
        d["forwards"] = c.forwards;
        d["states_evaluated"] = c.states_evaluated;
        d["max_states"] = c.max_states;
        d["inference_ns"] = c.inference_ns;
        d["total_ns"] = c.total_ns;
        return d;
    }
    void reset_counters() { reconstructor_->reset_counters(); }
    std::uint64_t accumulator_updates() const { return net_->updates(); }
    std::size_t parameter_bytes() const { return net_->parameter_bytes(); }
    std::size_t workspace_bytes() const { return net_->workspace_bytes(); }
    Doubles accumulators() const {
        const auto a = net_->accumulators();
        Doubles out(static_cast<py::ssize_t>(a.size()));
        std::copy(a.begin(), a.end(), out.mutable_data());
        return out;
    }

private:
    std::shared_ptr<inference::Nnue> net_;
    std::shared_ptr<search::NativeReconstructor> reconstructor_;
};

inline void bind_native_network(py::module_& m) {
    m.attr("extension_version") = NEGAMIX_EXT_VERSION;
    py::class_<NativeNetwork>(m, "NativeNetwork")
        .def(py::init<const py::dict&, const py::dict&>(), py::arg("weights"), py::arg("chart"))
        .def("reconstruct", &NativeNetwork::reconstruct, py::arg("queries"))
        .def("counters", &NativeNetwork::counters)
        .def("reset_counters", &NativeNetwork::reset_counters)
        .def("accumulators", &NativeNetwork::accumulators)
        .def_property_readonly("accumulator_updates", &NativeNetwork::accumulator_updates)
        .def_property_readonly("parameter_bytes", &NativeNetwork::parameter_bytes)
        .def_property_readonly("workspace_bytes", &NativeNetwork::workspace_bytes);
}

}  // namespace negamix::ext::binding
