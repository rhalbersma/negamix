// SPDX-License-Identifier: BSL-1.0
// Standalone measured exact-feedback teacher for KP3/KP13. The S0 binary is separate.
#include "negamix/games/kuhn.hpp"
#include "negamix/materialized.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace negamix;
using Array = py::array_t<double, py::array::c_style>;

namespace {
class MeasuredKuhn {
    ImplicitGame<games::Kuhn> game_;
    Materialized<games::Kuhn> arrays_;

    struct Meter {
        Materialized<games::Kuhn>& arrays;
        std::uint64_t passes = 0, histories = 0, realization_rows = 0;
        const auto& game() const { return arrays.game(); }
        auto& workspace() { return arrays.workspace(); }

        void count_history_pass() {
            ++passes;
            histories += arrays.arrays().histories();
        }

        void forward(const double* p) {
            arrays.forward(p);
            count_history_pass();
        }

        double evaluate(const double* p, int seat) {
            const auto root = arrays.evaluate(p, seat);
            count_history_pass();
            return root;
        }

        void realize(const double* p) {
            arrays.realization(p);
            realization_rows += game().rows();
        }

        void prepare_safeguard(const double* p) {
            forward(p);
            evaluate(p, 0);
            realize(p);
        }

        void evaluate_candidate(const double* p) {
            arrays.evaluate_candidate(p);
            count_history_pass();
        }
    };

    double* data(Array& value) const {
        if (value.ndim() != 2 || value.shape(0) != static_cast<py::ssize_t>(game_.rows())
            || value.shape(1) != game_.width() || !value.writeable())
            throw std::invalid_argument("invalid strategic array");
        return value.mutable_data();
    }

    template<class T>
    static py::array_t<T> copy(const std::vector<T>& src) {
        py::array_t<T> dst(src.size());
        std::copy(src.begin(), src.end(), dst.mutable_data());
        return dst;
    }

public:
    explicit MeasuredKuhn(int ranks) : game_(games::Kuhn(ranks)), arrays_(game_) {}

    py::dict histories() {
        const auto& t = arrays_.arrays();
        py::dict out;
        out["chance"] = copy(t.chance);
        out["payoff"] = copy(t.payoff);
        out["owners"] = copy(t.owners);
        out["info"] = copy(t.info);
        out["children"] = copy(t.children);
        out["reps"] = copy(t.reps);
        std::vector<std::int32_t> parents, seq;
        for (const auto& pair : game_.parents()) {
            parents.push_back(pair.info);
            parents.push_back(pair.action);
        }
        for (int seat : {0, 1})
            for (std::size_t h = 0; h < t.histories(); ++h) {
                const auto pair = t.seq[2*h + seat];
                seq.push_back(pair.info);
                seq.push_back(pair.action);
            }
        out["parents"] = copy(parents);
        out["seq"] = copy(seq);
        return out;
    }

    double exploit(Array current) {
        const auto result = arrays_.best_responses(data(current));
        return std::max(0., (result[0]+result[1])/2.);
    }

    py::tuple advance(Array current, Array regret, Array average, Array innovation,
                      std::int64_t start, std::int64_t end, int mode, py::tuple previous, py::object observe) {
        const bool observed = !observe.is_none();
        if (mode && observed) throw std::invalid_argument("guarded teacher cannot emit seat observations");
        if (end < start || start < 0 || mode < 0 || mode > 2)
            throw std::invalid_argument("invalid measured teacher request");
        StrategyView state{data(current), data(regret), data(average), data(innovation),
                           game_.rows(), static_cast<std::size_t>(game_.width())};
        PredictionBudget budget;
        if (mode) {
            if (previous.size() != 5) throw std::invalid_argument("invalid budget checkpoint");
            budget = PredictionBudget{previous[0].cast<double>(), previous[1].cast<std::int64_t>(),
                                      previous[2].cast<std::int64_t>(), previous[3].cast<std::array<std::uint64_t,3>>(),
                                      previous[4].cast<int>()};
            if (budget.regret_clock != start || budget.average_clock != start)
                throw std::invalid_argument("independent teacher clocks");
        }
        Meter meter{arrays_};
        PredictionWork measured;
        PredictionScratch scratch;
        {
            py::gil_scoped_release release;
            if (mode) {
                advance_safeguarded(meter, state, end-start, mode == 2, budget, scratch, &measured);
            } else {
                auto& w = arrays_.workspace();
                const auto& seats = game_.seats();
                for (auto clock = start; clock < end; ) {
                    ++clock;
                    for (int seat : {0, 1}) {
                        meter.forward(state.current);
                        const auto root = meter.evaluate(state.current, seat);
                        meter.realize(state.current);
                        apply_seat(state, w.q.data(), w.weighted.data(), game_.counts(), seats, seat,
                                   PredictiveDcfrPlus{2.3, 0., 5}, clock, clock);
                        measured.strategic_rows += std::count(seats.begin(), seats.end(), seat);
                        if (observed) {
                            py::gil_scoped_acquire acquire;
                            auto q = copy(w.q);
                            auto weighted = copy(w.weighted);
                            q.resize({current.shape(0), current.shape(1)});
                            weighted.resize({current.shape(0), current.shape(1)});
                            observe(clock, seat, root, q, weighted);
                        }
                    }
                }
            }
        }
        py::dict work;
        work["passes"] = meter.passes;
        work["history_visits"] = meter.histories;
        work["realization_rows"] = meter.realization_rows;
        work["strategic_rows"] = measured.strategic_rows;
        work["candidate_attempts"] = measured.attempts;
        work["candidate_policy_rows"] = measured.candidate_policy_rows;
        work["candidate_reach_rows"] = measured.candidate_reach_rows;
        work["interventions"] = measured.interventions;
        work["candidate_peak_scratch_bytes"] = scratch.bytes();
        return py::make_tuple(work,py::make_tuple(budget.account,budget.regret_clock,budget.average_clock,
                                                 budget.accepted,budget.mode));
    }
};
}

PYBIND11_MODULE(negamix_teacher_work, m) {
    py::class_<MeasuredKuhn>(m, "KuhnTeacher")
        .def(py::init<int>())
        .def("histories", &MeasuredKuhn::histories)
        .def("exploit", &MeasuredKuhn::exploit)
        .def("advance", &MeasuredKuhn::advance);
}
