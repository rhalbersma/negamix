// SPDX-License-Identifier: BSL-1.0
#include "negamix/negamix.hpp"

#include <stdexcept>
#include <iostream>

using namespace negamix;

void check(bool condition) {
    if (!condition) throw std::runtime_error("prediction budget check failed");
}

class ThrowingBackup : public Procedural<games::Matrix> {
public:
    using Procedural::Procedural;

    void evaluate_candidate(const double* p) {
        Procedural::evaluate_candidate(p);
        throw std::runtime_error("test backup failure");
    }
};

void test_failed_round() {
    ImplicitGame<games::Matrix> game(games::Matrix("pennies-biased"));
    Procedural<games::Matrix> normal(game);
    ThrowingBackup failing(game);
    auto table = StrategicTable::uniform(game.counts(), static_cast<std::size_t>(game.width()));
    auto initial = table;
    PredictionBudget budget;
    PredictionScratch scratch;
    advance_safeguarded(normal, table.view(), 3, true, budget, scratch);
    initial = table;
    const auto prior = budget;
    bool caught = false;
    try {
        advance_safeguarded(failing, table.view(), 1, true, budget, scratch);
    } catch (const std::runtime_error& error) {
        caught = std::string_view(error.what()) == "test backup failure";
    }
    check(caught);
    auto a = initial.view();
    auto b = table.view();
    check(std::equal(a.current, a.current + table.bytes()/sizeof(double), b.current));
    check(budget.account == prior.account && budget.accepted == prior.accepted);
    check(budget.regret_clock == prior.regret_clock && budget.average_clock == prior.average_clock);
    check(budget.clamps == prior.clamps && budget.worst_deficit == prior.worst_deficit);
}

void test_precision_clamp() {
    PredictionBudget budget;
    constexpr double eps = std::numeric_limits<double>::epsilon();
    auto proposal = [](Prediction rule) {
        Improvement j;
        j.add(1., 1.);
        j.add(1., -1.);
        j.add(1., rule == Prediction::monotone ? -eps : -1.);
        return j;
    };
    check(select_prediction(budget, false, 1., proposal) == Prediction::monotone);
    check(budget.account == 0. && budget.clamps == 1 && budget.worst_deficit == eps);
    bool caught = false;
    try {
        select_prediction(budget, false, 1., [](Prediction) {
            Improvement change;
            change.add(1., -1.);
            return change;
        });
    } catch (const std::runtime_error&) {
        caught = true;
    }
    check(caught && budget.clamps == 1 && budget.rounds() == 1);
}

int main() {
    test_failed_round();
    test_precision_clamp();
    // At zero prediction mass M retains the old policy. Raw and H use
    // regret matching's uniform fallback, including at a fresh clock.
    std::array<double, 2> played{}, zero{};
    const std::array previous{.25, .75};
    std::vector<long double> exits;
    for (Prediction rule : {Prediction::full, Prediction::half, Prediction::monotone}) {
        predict_row(played.data(), previous.data(), zero.data(), zero.data(), played.size(), .5, rule, exits);
        const std::array expected = rule == Prediction::monotone ? previous : std::array{.5, .5};
        check(played == expected);
    }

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
            check(budget.account >= 0.);
        }
        std::cout << mode << ' ' << raw << ' ' << budget.account << ' ' << budget.accepted[0]
                  << ' ' << budget.accepted[1] << ' ' << budget.accepted[2] << '\n';
        if (mode == 0) check(raw < -1.);
        else check(budget.rounds() == 2400 && budget.accepted[2] > 0);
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
        check(select_prediction(budget, half_first, .5, forced) == alternate);
        check(budget.account == 3.);
    }
}
