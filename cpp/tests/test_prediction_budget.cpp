// SPDX-License-Identifier: BSL-1.0
#include "negamix/safeguarded_optimizer.hpp"

#include <cassert>
#include <iostream>

using namespace negamix;

int main() {
    // PR #88's existing warm, undiscounted adversarial feedback. Identical
    // replicas have identical updates, so the ten groups are sufficient.
    const std::array<std::array<int, 6>, 5> rows{{
        {{3, 0, 2, 5, 6, 6}}, {{3, 2, 3, 5, 6, 6}}, {{5, 5, 6, 6, 5, 5}},
        {{6, 6, 5, 3, 0, 3}}, {{6, 6, 6, 3, 0, 3}}
    }};
    const std::array weights{50, 47, 83, 77, 20};
    std::array<std::array<double, 10>, 6> experiment{};
    std::array<double, 10> multiplicity{};
    for (std::size_t shift = 0; shift < 2; ++shift) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const std::size_t group = shift * rows.size() + i;
            multiplicity[group] = i == 0 ? 1e8 : 1.;
            const double scale = (shift ? .1 : 1.) * std::sqrt(weights[i] / multiplicity[group]);
            for (std::size_t t = 0; t < 6; ++t)
                experiment[t][group] = rows[i][(t + 6 - shift) % 6] * scale;
        }
    }
    for (int mode = 0; mode < 3; ++mode) {
        std::array<double, 10> prediction{}, p{}, g{};
        auto r = experiment[0];
        double mass = 0.;
        for (std::size_t a = 0; a < p.size(); ++a) {
            p[a] = multiplicity[a] * std::max(0., 2 * r[a] - experiment[5][a]);
            mass += p[a];
        }
        for (double& value : p) value /= mass;
        PredictionBudget budget;
        PredictionScratch scratch;
        double raw = 0.;
        for (std::size_t t = 0; t < 2400; ++t) {
            double baseline = 0.;
            for (std::size_t a = 0; a < p.size(); ++a) {
                g[a] = experiment[(t + 1) % 6][a] - experiment[t % 6][a];
                baseline += p[a] * g[a];
            }
            for (std::size_t a = 0; a < p.size(); ++a) {
                g[a] -= baseline;
                r[a] = std::max(0., r[a] + g[a]);
            }
            auto try_rule = [&](Prediction rule) {
                predict_row(prediction.data(), p.data(), r.data(), g.data(), p.size(),
                            1., rule, scratch.exits, multiplicity.data());
                Improvement out;
                for (std::size_t a = 0; a < p.size(); ++a) out.add(prediction[a], g[a]);
                return out;
            };
            if (mode == 0) raw += static_cast<double>(try_rule(Prediction::full).signed_value);
            else select_prediction(budget, mode == 2, 1., try_rule);
            p = prediction;
            assert(budget.account >= 0.);
        }
        std::cout << mode << ' ' << raw << ' ' << budget.account << ' ' << budget.accepted[0]
                  << ' ' << budget.accepted[1] << ' ' << budget.accepted[2] << '\n';
        if (mode == 0) assert(raw < -1.);
        else assert(budget.rounds() == 2400 && budget.accepted[2] > 0);
    }
    for (bool half_first : {false, true}) {
        PredictionBudget budget;
        const auto first = half_first ? Prediction::half : Prediction::full;
        const auto alternate = half_first ? Prediction::full : Prediction::half;
        auto forced = [&](Prediction rule) {
            Improvement change;
            change.add(1., rule == first ? -2. : 3.);
            return change;
        };
        assert(select_prediction(budget, half_first, .5, forced) == alternate);
        assert(budget.account == 3.);
    }
}
