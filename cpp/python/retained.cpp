// SPDX-License-Identifier: BSL-1.0
// Python boundary of the retained-regret representation (S10d'.1): optimizer-only kernels on
// caller-supplied feedback (for games whose traversal lives in Python, e.g. LP13), the clipped
// control's kernel on the same inputs, and the retained Mia occupation-flow optimizer.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <variant>
#include <vector>

#include "negamix/retained_mia.hpp"
#include "negamix/retained_optimizer.hpp"

namespace py = pybind11;
using namespace negamix;

namespace {

using Array = py::array_t<double, py::array::c_style>;
using Int64 = py::array_t<std::int64_t, py::array::c_style>;

double* writable(Array& a, std::size_t rows, std::size_t width, const char* what) {
    if (a.ndim() != 2 || static_cast<std::size_t>(a.shape(0)) != rows || static_cast<std::size_t>(a.shape(1)) != width)
        throw std::invalid_argument(std::string(what) + " must have shape (rows, width)");
    if (!a.writeable()) throw std::invalid_argument(std::string(what) + " must be writeable");
    return a.mutable_data();
}

const double* readable(const Array& a, std::size_t rows, std::size_t width, const char* what) {
    if (a.ndim() != 2 || static_cast<std::size_t>(a.shape(0)) != rows || static_cast<std::size_t>(a.shape(1)) != width)
        throw std::invalid_argument(std::string(what) + " must have shape (rows, width)");
    return a.data();
}

// The clipped schedules a retained regret applies to (optimizer.hpp schedule_named, without DCFR).
template <class F>
void with_retainable(const std::string& name, F&& f) {
    std::visit(
        [&](const auto& s) {
            if constexpr (Retainable<std::decay_t<decltype(s)>::kind>) f(s);
            else throw std::invalid_argument("retention applies to clipped schedules only (not dcfr)");
        },
        schedule_named(name));
}

struct SeatInputs {
    StrategyView view;
    const double* q;
    const double* weighted;
    std::span<const std::int64_t> counts, seats;
};

SeatInputs seat_inputs(Array& current, Array& regret, Array& average, Array& innovation, const Array& q,
                       const Array& weighted, const Int64& counts, const Int64& seats) {
    if (counts.ndim() != 1 || seats.ndim() != 1 || counts.shape(0) != seats.shape(0) || current.ndim() != 2)
        throw std::invalid_argument("counts and seats must be vectors over the rows");
    const auto n = static_cast<std::size_t>(counts.shape(0));
    const auto w = static_cast<std::size_t>(current.shape(1));
    for (std::size_t i = 0; i < n; ++i)
        if (counts.data()[i] < 1 || static_cast<std::size_t>(counts.data()[i]) > w)
            throw std::invalid_argument("counts must lie in [1, width]");
    return {{writable(current, n, w, "current"), writable(regret, n, w, "regret"), writable(average, n, w, "average"),
             writable(innovation, n, w, "innovation"), n, w},
            readable(q, n, w, "q"), readable(weighted, n, w, "weighted"), {counts.data(), n}, {seats.data(), n}};
}

mia::Turn make_turn(const Array& contest, const Array& continuation, const Array& chance) {
    if (continuation.ndim() != 2 || continuation.shape(0) < 1 || continuation.shape(0) > 3 ||
        continuation.shape(1) < 1 || continuation.shape(1) > 21)
        throw std::invalid_argument("invalid Mia continuation shape");
    const auto n = static_cast<std::size_t>(continuation.shape(0));
    const auto k = static_cast<std::size_t>(continuation.shape(1));
    if (static_cast<std::size_t>(contest.size()) != mia::types * k ||
        static_cast<std::size_t>(chance.size()) != mia::types)
        throw std::invalid_argument("Mia tensor size mismatch");
    return {n, k, {contest.data(), mia::types * k}, {continuation.data(), n * k}, {chance.data(), mia::types}};
}

}  // namespace

void bind_retained(py::module_& module) {
    auto m = module.def_submodule(
        "retained", "Brown-style negative-regret retention (representation only; no pruning)");

    m.def("apply_seat",
          [](Array current, Array regret, Array average, Array innovation, const Array& q, const Array& weighted,
             const Int64& counts, const Int64& seats, int seat, const std::string& schedule, std::int64_t rt,
             std::int64_t at, double nu) {
              const auto in = seat_inputs(current, regret, average, innovation, q, weighted, counts, seats);
              const RetainedView v{in.view, {nu}};
              with_retainable(schedule, [&](const auto& s) {
                  apply_seat_retained(v, in.q, in.weighted, in.counts, in.seats, seat, s, rt, at);
              });
          },
          py::arg("current").noconvert(), py::arg("regret").noconvert(), py::arg("average").noconvert(),
          py::arg("innovation").noconvert(), py::arg("q").noconvert(), py::arg("weighted").noconvert(),
          py::arg("counts").noconvert(), py::arg("seats").noconvert(), py::arg("seat"), py::arg("schedule"),
          py::arg("rt"), py::arg("at"), py::arg("nu"));

    // The unmodified clipped kernel on the same caller-supplied feedback (the control).
    m.def("control_apply_seat",
          [](Array current, Array regret, Array average, Array innovation, const Array& q, const Array& weighted,
             const Int64& counts, const Int64& seats, int seat, const std::string& schedule, std::int64_t rt,
             std::int64_t at) {
              const auto in = seat_inputs(current, regret, average, innovation, q, weighted, counts, seats);
              std::visit([&](const auto& s) { apply_seat(in.view, in.q, in.weighted, in.counts, in.seats, seat, s, rt, at); },
                         schedule_named(schedule));
          },
          py::arg("current").noconvert(), py::arg("regret").noconvert(), py::arg("average").noconvert(),
          py::arg("innovation").noconvert(), py::arg("q").noconvert(), py::arg("weighted").noconvert(),
          py::arg("counts").noconvert(), py::arg("seats").noconvert(), py::arg("seat"), py::arg("schedule"),
          py::arg("rt"), py::arg("at"));

    m.def("clipped", [](const Array& retained) {
        Array out(std::vector<py::ssize_t>(retained.shape(), retained.shape() + retained.ndim()));
        clipped_from_retained({retained.data(), static_cast<std::size_t>(retained.size())},
                              {out.mutable_data(), static_cast<std::size_t>(out.size())});
        return out;
    }, py::arg("retained").noconvert());

    m.def("from_clipped", [](const Array& clipped) {
        Array out(std::vector<py::ssize_t>(clipped.shape(), clipped.shape() + clipped.ndim()));
        retained_from_clipped({clipped.data(), static_cast<std::size_t>(clipped.size())},
                              {out.mutable_data(), static_cast<std::size_t>(out.size())});
        return out;
    }, py::arg("clipped").noconvert());

    // negamix_cpp.mia.advance with rx, ry holding R~ (same arguments plus nu).
    m.def("mia_advance", [](py::tuple buffers, const Array& contest, const Array& continuation, const Array& chance,
                            std::int64_t begin, std::int64_t end, int mode, double account,
                            std::array<std::uint64_t, 3> choices, std::uint64_t clamps, double deficit, double nu) {
        const auto turn = make_turn(contest, continuation, chance);
        if (buffers.size() != 6 || begin < 0 || end < begin || mode < 0 || mode > 5)
            throw std::invalid_argument("invalid Mia optimizer state or clock");
        std::array<std::span<double>, 6> state;
        std::vector<Array> keep;
        for (std::size_t i = 0; i < state.size(); ++i) {
            if (!py::isinstance<Array>(buffers[i]))
                throw std::invalid_argument("Mia buffers must be contiguous float64 arrays");
            auto array = py::reinterpret_borrow<Array>(buffers[i]);
            const auto n = i % 2 == 0 ? turn.roller_size() : turn.receiver_size();
            if (static_cast<std::size_t>(array.size()) != n) throw std::invalid_argument("Mia tensor size mismatch");
            state[i] = {array.mutable_data(), n};
            keep.push_back(array);
        }
        mia::Ledger out{account, choices, clamps, deficit};
        {
            py::gil_scoped_release release;
            if (mode < 4) {
                out = mia::advance_retained(turn, state, begin, end, mode, out, {nu});
            } else {
                // As the control: commit buffers and ledger only after the whole block succeeds.
                std::array<std::vector<double>, 6> staged;
                std::array<std::span<double>, 6> trial;
                for (std::size_t i = 0; i < state.size(); ++i) {
                    staged[i].assign(state[i].begin(), state[i].end());
                    trial[i] = staged[i];
                }
                out = mia::advance_retained(turn, trial, begin, end, mode, out, {nu});
                for (std::size_t i = 0; i < state.size(); ++i) std::ranges::copy(trial[i], state[i].begin());
            }
        }
        return py::make_tuple(out.account, out.choices, out.clamps, out.max_deficit);
    }, py::arg("state"), py::arg("contest").noconvert(), py::arg("continuation").noconvert(),
       py::arg("chance").noconvert(), py::arg("begin"), py::arg("end"), py::arg("mode"), py::arg("account"),
       py::arg("choices"), py::arg("clamps"), py::arg("max_deficit"), py::arg("nu"));
}
