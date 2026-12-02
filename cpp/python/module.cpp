// SPDX-License-Identifier: BSL-1.0
// Thin pybind11 boundary: bulk contiguous NumPy arrays in and out, no Python callbacks and no
// Python object construction inside traversals (the GIL is released around them).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <string>
#include <variant>

#include "negamix/negamix.hpp"

namespace py = pybind11;
using namespace negamix;

namespace {

using Array = py::array_t<double, py::array::c_style>;
using Int64 = py::array_t<std::int64_t, py::array::c_style>;

template <GameRules R>
struct Engine {
    explicit Engine(R rules, bool materialized) : game(std::move(rules)), procedural(game) {
        if (materialized) arrays.emplace(game);
    }
    ImplicitGame<R> game;
    Procedural<R> procedural;
    std::optional<Materialized<R>> arrays;
    std::optional<PublicBeliefs<R>> beliefs;
    std::vector<DecisionRecord> records;

    PublicBeliefs<R>& public_beliefs() {
        if (!beliefs) {
            beliefs.emplace(game);
            if (arrays) records = beliefs->decision_records();
        }
        return *beliefs;
    }
};

using AnyEngine = std::variant<std::unique_ptr<Engine<games::Matrix>>, std::unique_ptr<Engine<games::Kuhn>>,
                               std::unique_ptr<Engine<games::Leduc>>, std::unique_ptr<Engine<games::LD6>>>;

double* mutable_data(Array& a, std::size_t rows, std::size_t width, const char* what) {
    if (a.ndim() != 2 || static_cast<std::size_t>(a.shape(0)) != rows || static_cast<std::size_t>(a.shape(1)) != width)
        throw std::invalid_argument(std::string(what) + " must have shape (rows, width)");
    if (!a.writeable()) throw std::invalid_argument(std::string(what) + " must be writeable");
    return a.mutable_data();
}

template <class T>
py::array_t<T> to_numpy(const std::vector<T>& v, std::vector<py::ssize_t> shape) {
    py::array_t<T> out(shape);
    std::copy(v.begin(), v.end(), out.mutable_data());
    return out;
}

py::array_t<bool> to_bool(const std::vector<std::uint8_t>& v, std::vector<py::ssize_t> shape) {
    py::array_t<bool> out(shape);
    bool* d = out.mutable_data();
    for (std::size_t k = 0; k < v.size(); ++k) d[k] = v[k] != 0;
    return out;
}

MmdConfig mmd_config(const py::dict& d) {
    MmdConfig c;
    auto get = [&](const char* k) { return d.contains(k) ? py::object(d[k]) : py::object(py::none()); };
    if (auto v = get("mirror"); !v.is_none()) {
        const auto m = v.cast<std::string>();
        if (m == "entropy") c.mirror = Mirror::entropy;
        else if (m == "euclidean") c.mirror = Mirror::euclidean;
        else throw std::invalid_argument("mirror must be entropy or euclidean");
    }
    if (auto v = get("feedback"); !v.is_none()) {
        const auto f = v.cast<std::string>();
        if (f == "dilated") c.feedback = Feedback::dilated;
        else if (f == "local-cf") c.feedback = Feedback::local_counterfactual;
        else if (f == "local-cond") c.feedback = Feedback::local_conditional;
        else throw std::invalid_argument("feedback must be dilated, local-cf or local-cond");
    }
    if (auto v = get("magnet"); !v.is_none()) {
        const auto m = v.cast<std::string>();
        if (m == "fixed") c.magnet = MagnetRule::fixed;
        else if (m == "copy") c.magnet = MagnetRule::copy;
        else if (m == "mix") c.magnet = MagnetRule::mix;
        else throw std::invalid_argument("magnet must be fixed, copy or mix");
    }
    if (auto v = get("eta"); !v.is_none()) c.eta = v.cast<double>();
    if (auto v = get("alpha"); !v.is_none()) c.alpha = v.cast<double>();
    if (auto v = get("eta_power"); !v.is_none()) c.eta_power = v.cast<double>();
    if (auto v = get("alpha_power"); !v.is_none()) c.alpha_power = v.cast<double>();
    if (auto v = get("alternating"); !v.is_none()) c.alternating = v.cast<bool>();
    if (auto v = get("magnet_every"); !v.is_none()) c.magnet_every = v.cast<std::int64_t>();
    if (auto v = get("magnet_rate"); !v.is_none()) c.magnet_rate = v.cast<double>();
    if (auto v = get("eps"); !v.is_none()) c.eps = v.cast<double>();
    if (c.magnet_every < 1) throw std::invalid_argument("magnet_every must be positive");
    return c;
}

Mirror mirror_named(const std::string& m) {
    if (m == "entropy") return Mirror::entropy;
    if (m == "euclidean") return Mirror::euclidean;
    throw std::invalid_argument("mirror must be entropy or euclidean");
}

class Game {
public:
    Game(const std::string& name, const std::string& topology) : name_(name), topology_(topology) {
        if (topology != "procedural" && topology != "materialized")
            throw std::invalid_argument("topology must be 'procedural' or 'materialized'");
        const bool materialized = topology == "materialized";
        engine_ = std::visit(
            [&](auto&& rules) -> AnyEngine {
                using R = std::decay_t<decltype(rules)>;
                return std::make_unique<Engine<R>>(std::move(rules), materialized);
            },
            rules_named(name));
    }

    template <class F>
    decltype(auto) with(F&& f) {
        return std::visit([&](auto& e) -> decltype(auto) { return f(*e); }, engine_);
    }

    std::size_t rows() { return with([](auto& e) { return e.game.rows(); }); }
    std::size_t width() { return with([](auto& e) { return static_cast<std::size_t>(e.game.width()); }); }

    const double* policy_data(const Array& p) {
        if (p.ndim() != 2 || static_cast<std::size_t>(p.shape(0)) != rows() ||
            static_cast<std::size_t>(p.shape(1)) != width())
            throw std::invalid_argument("policy must have shape (rows, width)");
        return p.data();
    }

    void advance(Array current, Array regret, Array average, Array innovation, std::int64_t start, std::int64_t end,
                 const std::string& schedule, std::int64_t regret_clock, std::int64_t average_clock) {
        const std::size_t n = rows(), w = width();
        const StrategyView view{mutable_data(current, n, w, "current"), mutable_data(regret, n, w, "regret"),
                                mutable_data(average, n, w, "average"), mutable_data(innovation, n, w, "innovation"),
                                n, w};
        const AnySchedule sched = schedule_named(schedule);
        py::gil_scoped_release release;
        with([&](auto& e) {
            std::visit(
                [&](const auto& s) {
                    if (e.arrays) e.arrays->advance(view, s, start, end, regret_clock, average_clock);
                    else e.procedural.advance(view, s, start, end, regret_clock, average_clock);
                },
                sched);
        });
    }

    // One seat update of round t, returning (root value, q, weighted) for observers.
    py::tuple seat_step(Array current, Array regret, Array average, Array innovation, std::int64_t t, int seat,
                        const std::string& schedule) {
        const std::size_t n = rows(), w = width();
        const StrategyView view{mutable_data(current, n, w, "current"), mutable_data(regret, n, w, "regret"),
                                mutable_data(average, n, w, "average"), mutable_data(innovation, n, w, "innovation"),
                                n, w};
        const AnySchedule sched = schedule_named(schedule);
        Array q({n, w}), weighted({n, w});
        double root = 0.;
        with([&](auto& e) {
            std::visit(
                [&](const auto& s) {
                    Workspace* work;
                    if (e.arrays) {
                        e.arrays->forward(view.current);
                        root = e.arrays->evaluate(view.current, seat);
                        e.arrays->realization(view.current);
                        work = &e.arrays->workspace();
                    } else {
                        root = e.procedural.seat_values(view.current, seat);
                        e.procedural.realization(view.current);
                        work = &e.procedural.workspace();
                    }
                    std::copy(work->q.begin(), work->q.end(), q.mutable_data());
                    std::copy(work->weighted.begin(), work->weighted.end(), weighted.mutable_data());
                    apply_seat(view, work->q.data(), work->weighted.data(), e.game.counts(), e.game.seats(), seat, s, t,
                               t);
                },
                sched);
        });
        return py::make_tuple(root, q, weighted);
    }

    Array best_responses(const Array& p) {
        const double* data = policy_data(p);
        std::array<double, 2> v;
        {
            py::gil_scoped_release release;
            v = with([&](auto& e) { return e.arrays ? e.arrays->best_responses(data) : e.procedural.best_responses(data); });
        }
        Array out(2);
        out.mutable_data()[0] = v[0];
        out.mutable_data()[1] = v[1];
        return out;
    }

    double exploit(const Array& p) {
        const double* data = policy_data(p);
        py::gil_scoped_release release;
        return with([&](auto& e) { return e.arrays ? e.arrays->exploit(data) : e.procedural.exploit(data); });
    }

    Array policy(const Array& scores) {
        const double* data = policy_data(scores);
        Array out({rows(), width()});
        with([&](auto& e) { normalize_policy(data, out.mutable_data(), e.game.counts().data(), e.game.rows(), width()); });
        return out;
    }

    py::dict info() {
        return with([&](auto& e) {
            const auto& g = e.game;
            const std::size_t n = g.rows();
            Int64 groups({n, std::size_t{2}}), parents({n, std::size_t{2}});
            for (std::size_t i = 0; i < n; ++i) {
                groups.mutable_data()[2 * i] = g.groups()[i][0];
                groups.mutable_data()[2 * i + 1] = g.groups()[i][1];
                parents.mutable_data()[2 * i] = g.parents()[i].info;
                parents.mutable_data()[2 * i + 1] = g.parents()[i].action;
            }
            py::list paths;
            for (const auto& path : g.public_paths()) paths.append(py::tuple(py::cast(path)));
            py::dict d;
            d["groups"] = groups;
            d["parents"] = parents;
            d["counts"] = to_numpy(g.counts(), {static_cast<py::ssize_t>(n)});
            d["seats"] = to_numpy(g.seats(), {static_cast<py::ssize_t>(n)});
            d["occurrences"] = to_numpy(g.occurrences(), {static_cast<py::ssize_t>(n)});
            d["first_paths"] = to_numpy(g.first_paths(), {static_cast<py::ssize_t>(n)});
            d["width"] = g.width();
            d["channels"] = g.channels();
            d["observations"] = g.observations();
            d["paths"] = paths;
            d["histories"] = g.histories();
            d["edges"] = g.edges();
            d["decision_histories"] = g.decision_histories();
            d["terminal_histories"] = g.terminal_histories();
            d["max_depth"] = g.max_depth();
            d["public_nodes"] = g.public_nodes();
            d["representation_bytes"] = g.representation_bytes();
            d["topology_bytes"] = e.arrays ? e.arrays->arrays().bytes() : std::size_t{0};
            d["scratch_bytes"] = e.arrays ? e.arrays->scratch_bytes() : e.procedural.workspace().bytes();
            return d;
        });
    }

    // Materialized history arrays (for parity tests against generic_neural_tree.compile_tree).
    py::dict history_arrays() {
        return with([&](auto& e) {
            if (!e.arrays) throw std::logic_error("history arrays exist only for the materialized topology");
            const auto& t = e.arrays->arrays();
            const auto h = static_cast<py::ssize_t>(t.histories());
            py::dict d;
            std::vector<std::int64_t> children(t.children.begin(), t.children.end()), owners(t.owners.begin(), t.owners.end()),
                info(t.info.begin(), t.info.end()), reps(t.reps.begin(), t.reps.end()), seq(4 * t.histories());
            for (std::size_t k = 0; k < t.histories(); ++k)
                for (std::size_t s = 0; s < 2; ++s) {
                    seq[(s * t.histories() + k) * 2] = t.seq[2 * k + s].info;
                    seq[(s * t.histories() + k) * 2 + 1] = t.seq[2 * k + s].action;
                }
            d["children"] = to_numpy(children, {h, static_cast<py::ssize_t>(t.degree)});
            d["owners"] = to_numpy(owners, {h});
            d["info"] = to_numpy(info, {h});
            d["chance"] = to_numpy(t.chance, {h});
            d["payoff"] = to_numpy(t.payoff, {h});
            d["seq"] = to_numpy(seq, {2, h, 2});
            d["reps"] = to_numpy(reps, {static_cast<py::ssize_t>(t.reps.size())});
            return d;
        });
    }

    py::dict public_tables() {
        return with([&](auto& e) {
            auto& b = e.public_beliefs();
            const auto n = static_cast<py::ssize_t>(b.observations()), c = static_cast<py::ssize_t>(b.channels()),
                       w = static_cast<py::ssize_t>(b.width());
            py::dict d;
            d["seat"] = to_numpy(b.seat(), {n});
            d["legal"] = to_bool(b.legal(), {n, w});
            d["chance"] = to_numpy(b.chance(), {n, c, c});
            d["prior"] = to_numpy(b.prior(), {n, c, c});
            d["parent"] = to_numpy(b.parent(), {n, 2});
            d["depth"] = to_numpy(b.depth(), {n});
            d["type_prefix"] = to_numpy(b.type_prefix(), {n, 2, c});
            d["cfv_mask"] = to_bool(b.cfv_mask(), {n, 2, c, w + 1});
            d["scale"] = b.scale();
            d["channels"] = b.channels();
            d["ntypes"] = b.ntypes();
            d["factored"] = PublicBeliefs<typename std::decay_t<decltype(e.game)>::Rules>::model == BeliefModel::factored;
            d["matrix"] = PublicBeliefs<typename std::decay_t<decltype(e.game)>::Rules>::model == BeliefModel::matrix;
            if (!b.factor0().empty())
                d["chance_factors"] = py::make_tuple(to_numpy(b.factor0(), {n, c}), to_numpy(b.factor1(), {n, c}));
            d["bytes"] = b.bytes();
            return d;
        });
    }

    Array inputs(const Array& p) {
        const double* data = policy_data(p);
        return with([&](auto& e) {
            auto& b = e.public_beliefs();
            Array reach({b.observations(), std::size_t{2}, b.channels()});
            b.inputs(data, reach.mutable_data());
            return reach;
        });
    }

    const double* reach_data(const Array& reach, std::size_t n, std::size_t c) {
        if (reach.ndim() != 3 || static_cast<std::size_t>(reach.shape(0)) != n || reach.shape(1) != 2 ||
            static_cast<std::size_t>(reach.shape(2)) != c)
            throw std::invalid_argument("reach must have shape (observations, 2, channels)");
        return reach.data();
    }

    py::tuple posterior(const Array& reach) {
        return with([&](auto& e) {
            auto& b = e.public_beliefs();
            const std::size_t n = b.observations(), c = b.channels();
            Array joint({n, c * c}), total(n);
            b.posterior(reach_data(reach, n, c), joint.mutable_data(), total.mutable_data());
            return py::make_tuple(joint, total);
        });
    }

    py::tuple posterior_factors(const Array& reach) {
        return with([&](auto& e) {
            auto& b = e.public_beliefs();
            const std::size_t n = b.observations(), c = b.channels();
            Array b0({n, c}), b1({n, c});
            std::vector<std::uint8_t> possible(n);
            b.posterior_factors(reach_data(reach, n, c), b0.mutable_data(), b1.mutable_data(), possible.data());
            return py::make_tuple(b0, b1, to_bool(possible, {static_cast<py::ssize_t>(n)}));
        });
    }

    py::dict targets(const Array& p, std::optional<Array> reach) {
        const double* data = policy_data(p);
        return with([&](auto& e) {
            auto& b = e.public_beliefs();
            const std::size_t n = b.observations(), c = b.channels(), w = b.width();
            std::vector<double> own;
            const double* r;
            if (reach) {
                r = reach_data(*reach, n, c);
            } else {
                own.resize(n * 2 * c);
                b.inputs(data, own.data());
                r = own.data();
            }
            TargetArrays t;
            {
                py::gil_scoped_release release;
                t = e.arrays ? b.targets_materialized(*e.arrays, e.records, data, r) : b.targets_procedural(data, r);
            }
            const auto N = static_cast<py::ssize_t>(n), C = static_cast<py::ssize_t>(c), W = static_cast<py::ssize_t>(w);
            py::dict d;
            d["joint"] = t.joint.empty() ? py::object(py::none()) : py::object(to_numpy(t.joint, {N, C * C}));
            d["fallback"] = t.fallback.empty() ? py::object(py::none()) : py::object(to_numpy(t.fallback, {N, C * C}));
            d["reachable"] = to_bool(t.reachable, {N});
            d["weight"] = to_numpy(t.weight, {N});
            d["value"] = to_numpy(t.value, {N});
            d["cfv"] = to_numpy(t.cfv, {N, 2, C, W + 1});
            d["cfv_mask"] = to_bool(b.cfv_mask(), {N, 2, C, W + 1});
            d["conditional"] = to_numpy(t.conditional, {N, 2, C, W + 1});
            d["opponent_mass"] = to_numpy(t.opponent_mass, {N, 2, C});
            return d;
        });
    }

    template <class F>
    decltype(auto) with_mmd(F&& f) {
        return with([&](auto& e) -> decltype(auto) {
            if (e.arrays) {
                Mmd<std::decay_t<decltype(*e.arrays)>> m(*e.arrays);
                return f(e, m);
            }
            Mmd<std::decay_t<decltype(e.procedural)>> m(e.procedural);
            return f(e, m);
        });
    }

    const double* optional_rows(const std::optional<Array>& a, const char* what) {
        if (!a) return nullptr;
        return policy_data_named(*a, what);
    }
    const double* policy_data_named(const Array& p, const char* what) {
        if (p.ndim() != 2 || static_cast<std::size_t>(p.shape(0)) != rows() ||
            static_cast<std::size_t>(p.shape(1)) != width())
            throw std::invalid_argument(std::string(what) + " must have shape (rows, width)");
        return p.data();
    }
    const double* weights_data(const std::optional<Array>& w) {
        if (!w) return nullptr;
        if (w->ndim() != 1 || static_cast<std::size_t>(w->shape(0)) != rows())
            throw std::invalid_argument("weights must have shape (rows,)");
        return w->data();
    }

    std::uint64_t mmd_advance(Array policy, Array log_policy, Array magnet, Array log_magnet, Array average,
                              std::int64_t start, std::int64_t end, const py::dict& config,
                              std::optional<Array> tremble, std::optional<Array> weights) {
        const std::size_t n = rows(), w = width();
        const MmdConfig cfg = mmd_config(config);
        const MmdView view{mutable_data(policy, n, w, "policy"), mutable_data(log_policy, n, w, "log_policy"),
                           mutable_data(magnet, n, w, "magnet"), mutable_data(log_magnet, n, w, "log_magnet"),
                           mutable_data(average, n, w, "average"), optional_rows(tremble, "tremble"),
                           weights_data(weights), n, w};
        py::gil_scoped_release release;
        return with_mmd([&](auto&, auto& m) {
            m.advance(view, cfg, start, end);
            return m.traversals();
        });
    }

    py::dict mmd_regularized(Array policy, Array log_policy, Array magnet, Array log_magnet, double alpha,
                             const py::dict& config, std::optional<Array> tremble, std::optional<Array> weights) {
        const std::size_t n = rows(), w = width();
        const MmdConfig cfg = mmd_config(config);
        const MmdView view{mutable_data(policy, n, w, "policy"), mutable_data(log_policy, n, w, "log_policy"),
                           mutable_data(magnet, n, w, "magnet"), mutable_data(log_magnet, n, w, "log_magnet"),
                           nullptr, optional_rows(tremble, "tremble"), weights_data(weights), n, w};
        const Regularized r = with_mmd([&](auto&, auto& m) { return m.regularized(view, alpha, cfg); });
        py::dict d;
        d["best"] = py::make_tuple(r.best[0], r.best[1]);
        d["best_dual"] = py::make_tuple(r.best_dual[0], r.best_dual[1]);
        d["divergence"] = py::make_tuple(r.divergence[0], r.divergence[1]);
        d["value"] = r.value;
        d["gap"] = r.gap;
        return d;
    }

    Array perturbed_best_responses(const Array& sigma, double eps, std::optional<Array> tremble) {
        const double* s = policy_data_named(sigma, "sigma");
        const double* q = optional_rows(tremble, "tremble");
        if (eps != 0. && !q) throw std::invalid_argument("eps > 0 needs a tremble reference");
        const auto v = with_mmd([&](auto&, auto& m) { return m.perturbed_best_responses(s, eps, q); });
        Array out(2);
        out.mutable_data()[0] = v[0];
        out.mutable_data()[1] = v[1];
        return out;
    }

    py::tuple sequence_values(const Array& p) {
        const double* data = policy_data(p);
        Array g({rows(), width()});
        const auto roots = with([&](auto& e) {
            return e.arrays ? e.arrays->sequence_values(data, g.mutable_data())
                            : e.procedural.sequence_values(data, g.mutable_data());
        });
        return py::make_tuple(g, py::make_tuple(roots[0], roots[1]));
    }

    py::tuple counterfactual_values(const Array& p, int seat) {
        const double* data = policy_data(p);
        Array q({rows(), width()});
        double root = 0.;
        with([&](auto& e) {
            Workspace* work;
            if (e.arrays) {
                root = e.arrays->seat_values(data, seat);
                work = &e.arrays->workspace();
            } else {
                root = e.procedural.seat_values(data, seat);
                work = &e.procedural.workspace();
            }
            std::copy(work->q.begin(), work->q.end(), q.mutable_data());
        });
        return py::make_tuple(root, q);
    }

    Array counterfactual_mass(const Array& p, int seat) {
        const double* data = policy_data(p);
        Array out(rows());
        with([&](auto& e) {
            if (e.arrays) e.arrays->counterfactual_mass(data, seat, out.mutable_data());
            else e.procedural.counterfactual_mass(data, seat, out.mutable_data());
        });
        return out;
    }

    py::tuple mmd_prox(const Array& ell, double beta, int seat, const std::string& mirror, double eps,
                       std::optional<Array> tremble, std::optional<Array> weights) {
        const double* l = policy_data_named(ell, "ell");
        const double* q = optional_rows(tremble, "tremble");
        const double* wts = weights_data(weights);
        Array pi({rows(), width()}), log_pi({rows(), width()});
        std::fill(pi.mutable_data(), pi.mutable_data() + rows() * width(), 0.);
        std::fill(log_pi.mutable_data(), log_pi.mutable_data() + rows() * width(), 0.);
        const double root = with_mmd([&](auto&, auto& m) {
            return m.prox(seat, l, beta, mirror_named(mirror), eps, q, wts, pi.mutable_data(), log_pi.mutable_data());
        });
        return py::make_tuple(pi, log_pi, root);
    }

    py::tuple mmd_psi(const Array& pi, const Array& log_pi, int seat, const std::string& mirror, double eps,
                      std::optional<Array> tremble, std::optional<Array> weights) {
        const double* p = policy_data_named(pi, "policy");
        const double* lp = policy_data_named(log_pi, "log_policy");
        const double* q = optional_rows(tremble, "tremble");
        const double* wts = weights_data(weights);
        Array grad({rows(), width()});
        std::fill(grad.mutable_data(), grad.mutable_data() + rows() * width(), 0.);
        const double value = with_mmd([&](auto&, auto& m) {
            m.psi_gradient(seat, p, lp, mirror_named(mirror), eps, q, wts, grad.mutable_data());
            return m.psi_value(seat, p, lp, mirror_named(mirror), eps, q, wts);
        });
        return py::make_tuple(value, grad);
    }

    std::uint64_t perturbed_advance(Array current, Array regret, Array average, Array innovation, const Array& tremble,
                                    double eps, std::int64_t start, std::int64_t end, const std::string& schedule) {
        const std::size_t n = rows(), w = width();
        const StrategyView view{mutable_data(current, n, w, "current"), mutable_data(regret, n, w, "regret"),
                                mutable_data(average, n, w, "average"), mutable_data(innovation, n, w, "innovation"),
                                n, w};
        const double* q = policy_data_named(tremble, "tremble");
        const AnySchedule sched = schedule_named(schedule);
        py::gil_scoped_release release;
        return with_mmd([&](auto&, auto& m) {
            std::visit([&](const auto& s) { m.perturbed_advance(view, s, q, eps, start, end); }, sched);
            return m.traversals();
        });
    }

    const std::string& name() const { return name_; }
    const std::string& topology() const { return topology_; }

private:
    std::string name_, topology_;
    AnyEngine engine_;
};

}  // namespace

PYBIND11_MODULE(negamix_cpp, m) {
    m.doc() = "Negamix C++ strategic backend (procedural and materialized CFR, best response, belief targets)";
    py::class_<Game>(m, "Game")
        .def(py::init<const std::string&, const std::string&>(), py::arg("name"), py::arg("topology") = "procedural")
        .def_property_readonly("name", &Game::name)
        .def_property_readonly("topology", &Game::topology)
        .def("info", &Game::info)
        .def("history_arrays", &Game::history_arrays)
        .def("advance", &Game::advance, py::arg("current").noconvert(), py::arg("regret").noconvert(),
             py::arg("average").noconvert(), py::arg("innovation").noconvert(), py::arg("start"), py::arg("end"),
             py::arg("schedule") = "pdcfr+", py::arg("regret_clock") = 0, py::arg("average_clock") = 0)
        .def("seat_step", &Game::seat_step, py::arg("current").noconvert(), py::arg("regret").noconvert(),
             py::arg("average").noconvert(), py::arg("innovation").noconvert(), py::arg("t"), py::arg("seat"),
             py::arg("schedule") = "pdcfr+")
        .def("best_responses", &Game::best_responses, py::arg("policy"))
        .def("exploit", &Game::exploit, py::arg("policy"))
        .def("policy", &Game::policy, py::arg("scores"))
        .def("public_tables", &Game::public_tables)
        .def("inputs", &Game::inputs, py::arg("policy"))
        .def("posterior", &Game::posterior, py::arg("reach"))
        .def("posterior_factors", &Game::posterior_factors, py::arg("reach"))
        .def("targets", &Game::targets, py::arg("policy"), py::arg("reach") = py::none())
        .def("mmd_advance", &Game::mmd_advance, py::arg("policy").noconvert(), py::arg("log_policy").noconvert(),
             py::arg("magnet").noconvert(), py::arg("log_magnet").noconvert(), py::arg("average").noconvert(),
             py::arg("start"), py::arg("end"), py::arg("config"), py::arg("tremble") = py::none(),
             py::arg("weights") = py::none())
        .def("mmd_regularized", &Game::mmd_regularized, py::arg("policy").noconvert(),
             py::arg("log_policy").noconvert(), py::arg("magnet").noconvert(), py::arg("log_magnet").noconvert(),
             py::arg("alpha"), py::arg("config"), py::arg("tremble") = py::none(), py::arg("weights") = py::none())
        .def("perturbed_best_responses", &Game::perturbed_best_responses, py::arg("sigma"), py::arg("eps"),
             py::arg("tremble") = py::none())
        .def("sequence_values", &Game::sequence_values, py::arg("policy"))
        .def("counterfactual_values", &Game::counterfactual_values, py::arg("policy"), py::arg("seat"))
        .def("counterfactual_mass", &Game::counterfactual_mass, py::arg("policy"), py::arg("seat"))
        .def("mmd_prox", &Game::mmd_prox, py::arg("ell"), py::arg("beta"), py::arg("seat"), py::arg("mirror"),
             py::arg("eps") = 0., py::arg("tremble") = py::none(), py::arg("weights") = py::none())
        .def("mmd_psi", &Game::mmd_psi, py::arg("policy"), py::arg("log_policy"), py::arg("seat"), py::arg("mirror"),
             py::arg("eps") = 0., py::arg("tremble") = py::none(), py::arg("weights") = py::none())
        .def("perturbed_advance", &Game::perturbed_advance, py::arg("current").noconvert(), py::arg("regret").noconvert(),
             py::arg("average").noconvert(), py::arg("innovation").noconvert(), py::arg("tremble"), py::arg("eps"),
             py::arg("start"), py::arg("end"), py::arg("schedule") = "pdcfr+");
    m.attr("games") = py::make_tuple("pennies", "rps", "perturbed", "kuhn", "kuhn13", "leduc", "ld6");
}
