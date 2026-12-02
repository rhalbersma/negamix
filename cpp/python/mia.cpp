// SPDX-License-Identifier: BSL-1.0
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "negamix/mia.hpp"

namespace py = pybind11;
namespace mia = negamix::mia;

namespace {
using Array = py::array_t<double, py::array::c_style>;

mia::Policy view(const Array& x, std::size_t n) {
    if (static_cast<std::size_t>(x.size()) != n) throw std::invalid_argument("Mia tensor size mismatch");
    return {x.data(), n};
}

mia::Turn make_turn(const Array& contest, const Array& continuation, const Array& chance) {
    if (continuation.ndim() != 2 || continuation.shape(0) < 1 || continuation.shape(0) > 3 ||
        continuation.shape(1) < 1 || continuation.shape(1) > 21)
        throw std::invalid_argument("invalid Mia continuation shape");
    const auto n = static_cast<std::size_t>(continuation.shape(0));
    const auto k = static_cast<std::size_t>(continuation.shape(1));
    return {n, k, view(contest, mia::types*k), view(continuation, n*k), view(chance, mia::types)};
}
} // namespace

void bind_mia(py::module_& module) {
    auto m = module.def_submodule("mia", "Native cash-game Mia occupation-flow backend");
    m.def("advance", [](py::tuple buffers, const Array& contest, const Array& continuation, const Array& chance,
                        std::int64_t begin, std::int64_t end, int mode, double account,
                        std::array<std::uint64_t,3> choices, std::uint64_t clamps, double deficit) {
        const auto turn = make_turn(contest, continuation, chance);
        if (buffers.size() != 6 || begin < 0 || end < begin || mode < 0 || mode > 5)
            throw std::invalid_argument("invalid Mia optimizer state or clock");
        std::array<std::span<double>,6> state;
        for (std::size_t i = 0; i < state.size(); ++i) {
            if (!py::isinstance<Array>(buffers[i]))
                throw std::invalid_argument("Mia buffers must be contiguous float64 arrays");
            auto array = py::reinterpret_borrow<Array>(buffers[i]);
            const auto n = i % 2 == 0 ? turn.roller_size() : turn.receiver_size();
            view(array, n);
            state[i] = {array.mutable_data(), n};
        }
        mia::Ledger out{account, choices, clamps, deficit};
        {
            py::gil_scoped_release release;
            if (mode < 4) {
                out = mia::advance(turn, state, begin, end, mode, out);
            } else {
                // Commit buffers and the returned ledger only after the whole
                // block succeeds. A failed monotone bound leaves both intact.
                std::array<std::vector<double>,6> staged;
                std::array<std::span<double>,6> trial;
                for (std::size_t i = 0; i < state.size(); ++i) {
                    staged[i].assign(state[i].begin(), state[i].end());
                    trial[i] = staged[i];
                }
                out = mia::advance(turn, trial, begin, end, mode, out);
                for (std::size_t i = 0; i < state.size(); ++i)
                    std::ranges::copy(trial[i], state[i].begin());
            }
        }
        return py::make_tuple(out.account, out.choices, out.clamps, out.max_deficit);
    }, py::arg("state"), py::arg("contest").noconvert(), py::arg("continuation").noconvert(),
       py::arg("chance").noconvert(), py::arg("begin"), py::arg("end"), py::arg("mode"),
       py::arg("account"), py::arg("choices"), py::arg("clamps"), py::arg("max_deficit"));

    m.def("feedback", [](const Array& sender, const Array& defender, const Array& contest,
                         const Array& continuation, const Array& chance) {
        const auto turn = make_turn(contest, continuation, chance);
        const auto x = view(sender, turn.roller_size()), y = view(defender, turn.receiver_size());
        const auto n = static_cast<py::ssize_t>(turn.throws), k = static_cast<py::ssize_t>(turn.claims);
        py::array_t<double> qx({n, static_cast<py::ssize_t>(mia::types), k+1});
        py::array_t<double> qy({n, k, py::ssize_t{2}});
        py::array_t<double> mass({n, k});
        auto sx = std::span(qx.mutable_data(), x.size()), sy = std::span(qy.mutable_data(), y.size());
        auto r = std::span(mass.mutable_data(), y.size()/2);
        {
            py::gil_scoped_release release;
            std::vector<double> flux(x.size()), challenged(r.size());
            mia::roller_values(turn, x, y, sx);
            mia::occupation(turn, x, flux, challenged, r);
            mia::receiver_values(turn, challenged, r, sy);
        }
        return py::make_tuple(qx, qy, mass);
    }, py::arg("sender").noconvert(), py::arg("defender").noconvert(), py::arg("contest").noconvert(),
       py::arg("continuation").noconvert(), py::arg("chance").noconvert());

    m.def("best_sender", [](const Array& defender, const Array& contest,
                            const Array& continuation, const Array& chance) {
        const auto turn = make_turn(contest, continuation, chance);
        const auto d = view(defender, turn.receiver_size()/2);
        py::gil_scoped_release release;
        return mia::best_sender(turn, d);
    }, py::arg("defender").noconvert(), py::arg("contest").noconvert(), py::arg("continuation").noconvert(),
       py::arg("chance").noconvert());

    m.def("best_receiver", [](const Array& sender, const Array& contest,
                              const Array& continuation, const Array& chance) {
        const auto turn = make_turn(contest, continuation, chance);
        const auto p = view(sender, turn.roller_size());
        py::gil_scoped_release release;
        return mia::best_receiver(turn, p);
    }, py::arg("sender").noconvert(), py::arg("contest").noconvert(), py::arg("continuation").noconvert(),
       py::arg("chance").noconvert());
}
