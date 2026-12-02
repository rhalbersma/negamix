// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <optional>
#include <random>
#include <type_traits>

#include "games/leduc.hpp"
#include "nnue_leduc.hpp"
#include "optimizer.hpp"
#include "public_frontier.hpp"
#include "policy_belief.hpp"
#include "sog_steps.hpp"

namespace negamix {

struct SoGWork {
    std::uint64_t history_visits = 0, boundary_queries = 0, expansion_visits = 0;
    std::uint64_t resolves = 0, action_updates = 0, backup_passes = 0, inference_queries = 0;
    std::uint64_t root_belief_queries = 0, extra_belief_bytes = 0;
    std::uint64_t belief_updates = 0, belief_state_bytes = 0, factor_table_bytes = 0, support_table_bytes = 0;
};

class LeducSoG {
    using Rules = games::Leduc;
    using Game = ImplicitGame<Rules>;
    using Ctx = Game::Ctx;
    using Ranks = std::array<double, 3>;
    using Factors = LeducNNUE::Ranges;
    using Rows = std::array<int, 3>;
    using Flags = std::vector<std::uint8_t>;

    struct Forest {
        std::vector<Ctx> roots;
        std::vector<SeatPair> entry;
        std::optional<Ranks> cap;
    };

    struct Boundary {
        const Flags& active;
        const std::vector<Factors>& messages;

        bool stops(const Game& game, const Ctx& ctx) const {
            const int actor = Rules::actor(ctx.state);
            return actor == terminal_actor || (actor >= 0 && !active[game.observation(ctx)]);
        }

        SeatPair values(const Game& game, const Ctx& ctx) const {
            if (Rules::actor(ctx.state) == terminal_actor) {
                const double v = TerminalPayoff::value(game, ctx);
                return {v, -v};
            }
            const auto& leaf = messages[game.observation(ctx)];
            return {leaf[ctx.state.cards[0]], leaf[3 + ctx.state.cards[1]]};
        }
    };

public:
    enum class Input { exact, propagated_root, learned_inner, learned_both, exact_path, fine_path, coarse_path };

    using Seeds = std::array<std::vector<std::uint32_t>, 2>;

    struct ResolveTrace {
        int hero, observation;
        std::vector<std::uint64_t> paths;
        std::vector<SeatPair> reach;
        std::optional<Ranks> cap;
        std::vector<int> expansions;
    };

    struct Deployment {
        std::vector<double> policy;
        SoGWork work;
        std::vector<ResolveTrace> trace;
    };

    struct LocalResult {
        std::vector<double> policy;
        SoGWork work;
        struct Reached {
            std::uint64_t path;
            SeatPair reach;
            double cap_term;
        };
        std::vector<Reached> reached;
        struct Handoff {
            int observation;
            std::vector<SeatPair> entry;
            Ranks cap;
        };
        std::vector<Handoff> handoffs;
        std::optional<std::pair<int, Factors>> query;
    };

    LeducSoG() : game_(Rules{}), parent_(game_.observations(), -1), rows_(game_.observations()),
                 seats_(game_.observations()), uniform_(game_.rows() * width) {
        const auto& paths = game_.public_paths();
        children_.resize(paths.size());
        action_.resize(paths.size());
        for (std::size_t o = 0; o < paths.size(); ++o) {
            if (paths[o].empty()) { first_ = static_cast<int>(o); continue; }
            for (std::size_t a = 0; a < paths.size(); ++a)
                if (paths[a].size() < paths[o].size() &&
                    (parent_[o] < 0 || paths[a].size() > paths[parent_[o]].size()) &&
                    std::equal(paths[a].begin(), paths[a].end(), paths[o].begin()))
                    parent_[o] = static_cast<int>(a);
            if (parent_[o] < 0) throw std::logic_error("disconnected public tree");
            children_[parent_[o]].push_back(static_cast<int>(o));
            action_[o] = paths[o][paths[parent_[o]].size()];
        }
        breadth_.reserve(paths.size());
        breadth_.push_back(first_);
        for (std::size_t i = 0; i < breadth_.size(); ++i) {
            const auto& next = children_[breadth_[i]];
            for (int child : next) breadth_.push_back(child);
        }
        for (std::size_t i = 0; i < game_.rows(); ++i) {
            auto [o, rank] = game_.groups()[i];
            rows_[o][rank] = static_cast<int>(i);
            seats_[o] = static_cast<int>(game_.seats()[i]);
            for (int a = 0; a < game_.counts()[i]; ++a) uniform_[width*i + a] = 1. / game_.counts()[i];
        }
        for (std::size_t o = 0; o < paths.size(); ++o) {
            if (parent_[o] >= 0 && (action_[o] < 0 || action_[o] >= game_.counts()[rows_[parent_[o]][0]]))
                throw std::logic_error("invalid public action coordinate");
        }
    }

    std::size_t rows() const { return game_.rows(); }
    std::size_t observations() const { return rows_.size(); }

    Deployment evaluate(LeducNNUE& network, int budget, const Seeds& seeds, bool record = false,
                        Input source = Input::exact) const {
        if (budget < 0) throw std::invalid_argument("simulation budget must be nonnegative");
        if (budget > 0)
            for (const auto& stream : seeds)
                if (stream.size() < observations()) throw std::invalid_argument("insufficient resolve seeds");
        Deployment out{uniform_, {}, {}};
        if (budget == 0) {
            direct(network, out, source);
            return out;
        }
        Scratch scratch(game_.rows(), observations(), path_input(source));
        out.work.factor_table_bytes = scratch.factors.capacity()*sizeof(Factors);
        out.work.support_table_bytes = scratch.support.capacity()*sizeof(std::uint8_t);
        if (path_input(source)) {
            out.work.belief_state_bytes = source == Input::exact_path ? sizeof(ExactPathBelief)
                : source == Input::fine_path ? sizeof(FinePathBelief) : sizeof(CoarsePathBelief);
        }
        if (source == Input::propagated_root) {
            scratch.propagated.resize(observations());
            out.work.extra_belief_bytes = scratch.propagated.capacity()*sizeof(Factors)+sizeof(Factors);
        }
        for (int hero = 0; hero < 2; ++hero) {
            std::vector<Forest> pending(observations());
            pending[first_] = initial_forest();
            std::size_t draw = 0;
            for (int o : breadth_) {
                auto forest = std::move(pending[o]);
                if (std::none_of(forest.entry.begin(), forest.entry.end(),
                                 [hero](const SeatPair& x) { return x[hero] != 0.; })) continue;
                ResolveTrace* trace = nullptr;
                if (record) {
                    out.trace.push_back({hero, o, {}, forest.entry, forest.cap, {}});
                    trace = &out.trace.back();
                    for (const auto& ctx : forest.roots) trace->paths.push_back(ctx.path);
                }
                solve<false>(network, scratch, forest, pending, o, hero, budget, seeds[hero][draw++], out.work,
                             trace, nullptr, false, source);
                if (seats_[o] == hero) copy_rows(o, scratch.average_policy, out.policy);
            }
        }
        return out;
    }

    LocalResult resolve(LeducNNUE& network, std::span<const std::uint64_t> paths,
                        const std::vector<SeatPair>& entry, std::optional<Ranks> cap, int hero,
                        int budget, std::uint32_t seed, bool record_query) const {
        if (hero < 0 || hero > 1 || budget < 1 || paths.empty() ||
            paths.size() > Rules::max_edges || paths.size() != entry.size())
            throw std::invalid_argument("invalid local public resolve");
        Forest forest{{}, entry, cap};
        for (auto path : paths) forest.roots.push_back(sog_context(game_, path));
        const int o = game_.observation(forest.roots.front());
        if (o < 0 || std::any_of(forest.roots.begin(), forest.roots.end(), [&](const Ctx& ctx) {
            return Rules::actor(ctx.state) < 0 || game_.observation(ctx) != o;
        })) throw std::invalid_argument("invalid private contexts at the local root");
        LocalResult out;
        Scratch scratch(game_.rows(), observations());
        std::vector<Forest> pending(observations());
        solve<true>(network, scratch, forest, pending, o, hero, budget, seed, out.work, nullptr, &out, record_query, Input::exact);
        out.policy = std::move(scratch.average_policy);
        return out;
    }

private:
    static constexpr int width = 3;
    static constexpr double mix = .5, exploration = 1.25;

    struct Scratch {
        std::vector<double> p, prior, regret, average, average_policy, visits, q, pooled_q, mass, pooled_mass, own;
        std::vector<Factors> propagated;
        Flags active, queried, support;
        std::vector<Factors> factors, messages;
        std::vector<std::array<double, 9>> cap_terms;
        explicit Scratch(std::size_t rows, std::size_t obs, bool path = false)
            : p(rows*width), prior(p), regret(p), average(p), average_policy(p), visits(p),
              q(p), pooled_q(p), mass(rows), pooled_mass(rows), own(rows), active(obs), queried(obs),
              support(path ? obs : 0), factors(path ? 0 : obs), messages(obs), cap_terms(obs) {}
    };

    static void clear(auto& v) { std::fill(v.begin(), v.end(), typename std::decay_t<decltype(v)>::value_type{}); }

    Forest initial_forest() const {
        Forest f;
        const auto ctx = game_.root();
        EdgeBuffer<Rules> edges;
        game_.expand(ctx, edges);
        for (std::size_t a = 0; a < edges.size(); ++a) {
            f.roots.push_back(game_.child(ctx, static_cast<int>(a), edges[a], chance_actor, -1));
            f.entry.push_back({1., 1.});
        }
        return f;
    }

    void copy_rows(int o, const std::vector<double>& src, std::vector<double>& dst) const {
        for (int row : rows_[o]) std::copy_n(src.data() + row*width, width, dst.data() + row*width);
    }

    static int deal(const Ctx& ctx) { return 3*ctx.state.cards[0] + ctx.state.cards[1]; }

    static void set_factors(Factors& factors, const Ctx& ctx, const SeatPair& reach) {
        factors[ctx.state.cards[0]] = reach[0];
        factors[3 + ctx.state.cards[1]] = reach[1];
    }

    static Factors normalize_factors(Factors factors) {
        for (int s : {0, 3}) {
            const auto sum = pairwise_sum(factors.data() + s, 3);
            if (sum > 0.) for (int k = s; k < s + 3; ++k) factors[k] /= sum;
        }
        return factors;
    }

    static LeducNNUE::Output query(LeducNNUE& net, int o, const Factors& factors, SoGWork& work, LeducNNUE::Belief source) {
        ++work.inference_queries;
        return net.infer(static_cast<std::size_t>(o), factors, source);
    }

    void set_prior(int o, const LeducNNUE::Policy& p, std::vector<double>& policy) const {
        for (int rank = 0; rank < 3; ++rank)
            std::copy_n(p.data() + rank*width, width, policy.data() + rows_[o][rank]*width);
    }

    static bool path_input(Input s) {
        return s == Input::exact_path || s == Input::fine_path || s == Input::coarse_path;
    }

    static bool learned_root(Input s) {
        return s == Input::propagated_root || s == Input::learned_both;
    }

    static bool learned_inner(Input s) {
        return s == Input::learned_inner || s == Input::learned_both;
    }

    static LeducNNUE::Belief belief_source(bool learned) {
        return learned ? LeducNNUE::Belief::learned : LeducNNUE::Belief::exact;
    }

    void direct(LeducNNUE& network, Deployment& out, Input source) const {
        std::vector<Forest> pending(observations());
        pending[first_] = initial_forest();
        Flags active(observations());
        std::vector<Factors> unused(observations());
        for (int o : breadth_) {
            auto forest = std::move(pending[o]);
            Factors factors{};
            for (std::size_t k = 0; k < forest.roots.size(); ++k)
                set_factors(factors, forest.roots[k], forest.entry[k]);
            set_prior(o, query(network, o, normalize_factors(factors), out.work, belief_source(learned_root(source))).policy, out.policy);
            ++out.work.boundary_queries;
            active[o] = true;
            Boundary boundary{active, unused};
            PublicFrontier walk(game_, boundary, out.policy.data());
            auto observe = [&](const Ctx& ctx, SeatPair reach, int actor, int, bool) {
                ++out.work.history_visits;
                if (actor >= 0) {
                    const int child = game_.observation(ctx);
                    if (parent_[child] == o) {
                        pending[child].roots.push_back(ctx);
                        pending[child].entry.push_back(reach);
                    }
                }
            };
            for (std::size_t k = 0; k < forest.roots.size(); ++k)
                walk.forward(forest.roots[k], forest.entry[k], observe);
            active[o] = false;
        }
    }

    static SeatPair follow_reach(const Forest& forest, std::size_t k, int hero, const Factors& follow) {
        auto reach = forest.entry[k];
        if (forest.cap) {
            const auto foe = 1 - hero;
            const auto rank = forest.roots[k].state.cards[foe];
            reach[foe] = (1. - mix)*reach[foe] + mix*follow[2*rank];
        }
        return reach;
    }

    static void update_gadget(const Forest& forest, int hero, std::span<const SeatPair> values,
                              double retain, double forecast, Factors& follow, Factors& regret) {
        const auto foe = 1 - hero;
        Ranks scores{};
        for (std::size_t k = 0; k < forest.roots.size(); ++k) {
            const auto& ctx = forest.roots[k];
            scores[ctx.state.cards[foe]] += ctx.chance * forest.entry[k][hero] * values[k][foe];
        }
        Factors next{};
        for (int rank = 0; rank < 3; ++rank) {
            const double diff = scores[rank] - (*forest.cap)[rank];
            const int i = 2*rank;
            const SeatPair gain{follow[i+1]*diff, -follow[i]*diff};
            for (int a = 0; a < 2; ++a) {
                regret[i+a] = std::max(0., retain*regret[i+a] + gain[a]);
                next[i+a] = std::max(0., forecast*regret[i+a] + gain[a]);
            }
            const double mass = next[i] + next[i+1];
            follow[i] = mass > 0. ? next[i]/mass : .5;
            follow[i+1] = mass > 0. ? next[i+1]/mass : .5;
        }
    }

    template<class Belief>
    void path_queries(LeducNNUE& network, Scratch& s, const std::vector<double>& policy,
                      int root, const Factors& root_factors, SoGWork& work) const {
        auto visit = [&](auto&& recurse, int obs, const Belief& state) -> void {
            if (s.queried[obs]) {
                // All treatments receive the exact entry message at the current resolve root.
                const auto f = normalize_factors(obs == root ? root_factors : state.decode());
                auto prediction = query(network, obs, f, work, LeducNNUE::Belief::exact);
                set_prior(obs, prediction.policy, s.prior);
                if (obs != root) {
                    ++work.boundary_queries;
                    for (int seat = 0; seat < 2; ++seat)
                        if (!(s.support[obs] & (1 << (1-seat))))
                            std::fill_n(prediction.values.data()+3*seat, 3, 0.);
                    s.messages[obs] = prediction.values;
                }
            }
            if (!s.active[obs]) return;
            for (const int child : children_[obs]) {
                if (!s.active[child] && !s.queried[child]) continue;
                ActionLikelihood likelihood;
                for (int k = 0; k < 3; ++k)
                    likelihood[k] = policy[rows_[obs][k]*width+action_[child]];
                auto next = state;
                next.update(seats_[obs], likelihood);
                ++work.belief_updates;
                recurse(recurse, child, next);
            }
        };
        visit(visit, root, Belief(root_factors));
    }

    template<bool Actor, class ObserveQuery>
    void pass(LeducNNUE& network, Scratch& s, const Forest& forest, const SeatPair* entry, int o, int hero,
              const std::vector<double>& policy, double cap_weight, double total_weight,
              std::vector<Forest>* pending, SeatPair* values, SoGWork& work, Input source,
              const Factors& root_belief, ObserveQuery observe_query) const {
        clear(s.queried);
        clear(s.factors);
        clear(s.support);
        clear(s.q);
        clear(s.mass);
        std::fill(s.own.begin(), s.own.end(), -1.);
        Boundary boundary{s.active, s.messages};
        PublicFrontier walk(game_, boundary, policy.data());
        auto enter = [&](const Ctx& ctx, SeatPair reach, int actor, int info, bool stop) {
            work.history_visits += 2;
            if (actor < 0) return;
            const int obs = game_.observation(ctx);
            if (!stop) s.own[info] = reach[actor];
            if (stop || obs == o) {
                s.queried[obs] = true;
                if (path_input(source)) {
                    for (int seat = 0; seat < 2; ++seat)
                        if (reach[seat] > 0.) s.support[obs] |= static_cast<std::uint8_t>(1 << seat);
                } else {
                    set_factors(s.factors[obs], ctx, reach);
                }
            }
            if (pending && parent_[obs] == o) {
                auto& f = (*pending)[obs];
                if (!f.cap) f.cap = Ranks{};
                (*f.cap)[ctx.state.cards[1-hero]] += s.cap_terms[obs][deal(ctx)] / total_weight;
                f.roots.push_back(ctx);
                f.entry.push_back(reach);
            }
        };
        if (source == Input::propagated_root) {
            clear(s.propagated);
            auto collect = [&](const Ctx& ctx, SeatPair reach, SeatPair belief, int actor, int info, bool stop) {
                enter(ctx, reach, actor, info, stop);
                if (actor >= 0 && stop) set_factors(s.propagated[game_.observation(ctx)], ctx, belief);
            };
            for (std::size_t k = 0; k < forest.roots.size(); ++k) {
                const auto& ctx = forest.roots[k];
                walk.forward_belief(ctx, entry[k], {root_belief[ctx.state.cards[0]],
                                                  root_belief[3+ctx.state.cards[1]]}, collect);
            }
        } else {
            for (std::size_t k = 0; k < forest.roots.size(); ++k) walk.forward(forest.roots[k], entry[k], enter);
        }
        if (path_input(source)) {
            Factors factors{};
            for (std::size_t k = 0; k < forest.roots.size(); ++k)
                set_factors(factors, forest.roots[k], entry[k]);
            if (source == Input::exact_path) path_queries<ExactPathBelief>(network, s, policy, o, factors, work);
            else if (source == Input::fine_path) path_queries<FinePathBelief>(network, s, policy, o, factors, work);
            else path_queries<CoarsePathBelief>(network, s, policy, o, factors, work);
        } else for (std::size_t obs = 0; obs < observations(); ++obs) if (s.queried[obs]) {
            const auto& f = s.factors[obs];
            const auto normalized = normalize_factors(f);
            if constexpr (Actor) if (static_cast<int>(obs) != o) observe_query(static_cast<int>(obs), normalized);
            const bool at_root = static_cast<int>(obs) == o;
            const auto belief = (source == Input::propagated_root && !at_root)
                ? normalize_factors(s.propagated[obs]) : normalized;
            auto prediction = query(network, static_cast<int>(obs), belief, work,
                                    belief_source(at_root ? learned_root(source) : learned_inner(source)));
            set_prior(static_cast<int>(obs), prediction.policy, s.prior);
            if (static_cast<int>(obs) != o) {
                ++work.boundary_queries;
                for (int seat = 0; seat < 2; ++seat)
                    if (pairwise_sum(f.data() + 3*(1-seat), 3) <= 0.)
                        std::fill_n(prediction.values.data() + 3*seat, 3, 0.);
                s.messages[obs] = prediction.values;
            }
        }
        auto leave = [&](const Ctx& ctx, SeatPair reach, int actor, SeatPair value) {
            if (cap_weight == 0. || actor < 0) return;
            const int obs = game_.observation(ctx);
            if (parent_[obs] == o || (Actor && obs == o))
                s.cap_terms[obs][deal(ctx)] += cap_weight * ctx.chance * reach[hero] * value[1-hero];
        };
        for (std::size_t k = forest.roots.size(); k-- > 0;)
            values[k] = walk.backward(forest.roots[k], entry[k], s.q, s.mass, leave);
    }

    template<bool Actor>
    void solve(LeducNNUE& network, Scratch& s, const Forest& forest, std::vector<Forest>& pending,
               int o, int hero, int budget, std::uint32_t seed, SoGWork& work, ResolveTrace* trace,
               LocalResult* local, bool record_query, Input source) const {
        s.p = s.prior = uniform_;
        clear(s.active);
        clear(s.average);
        clear(s.regret);
        clear(s.visits);
        clear(s.cap_terms);
        s.active[o] = true;
        Factors follow, gadget{}, average_follow{};
        follow.fill(.5);
        std::mt19937 rng(seed);
        auto draw = [&]() {
            const auto a = rng() >> 5, b = rng() >> 6;
            return (static_cast<double>(a) * 67108864. + static_cast<double>(b)) / 9007199254740992.;
        };
        std::uint64_t seen_queries = 0;
        auto observe_query = [&](int observation, const Factors& factors) {
            if (record_query && draw()*static_cast<double>(++seen_queries) < 1.)
                local->query = std::pair{observation, factors};
        };
        std::array<SeatPair, Rules::max_edges> entry{}, expansion_entry{}, values{};
        double total_weight = 0.;
        Factors root_belief{};
        if (source == Input::propagated_root) {
            root_belief = network.belief_factors(static_cast<std::size_t>(o));
            ++work.root_belief_queries;
        }
        ++work.resolves;
        for (int t = 1; t <= budget; ++t) {
            const double w = std::pow(static_cast<double>(t), 5.);
            const double retain = discount(t-1, 2.3, 1.), forecast = discount(t, 2.3, 1.);
            total_weight += w;
            for (int seat = 0; seat < 2; ++seat) {
                for (std::size_t k = 0; k < forest.roots.size(); ++k)
                    entry[k] = follow_reach(forest, k, hero, follow);
                if (seat == 0) expansion_entry = entry;
                pass<Actor>(network, s, forest, entry.data(), o, hero, s.p, seat == 1-hero ? w : 0.,
                     total_weight, nullptr, values.data(), work, source, root_belief, observe_query);
                ++work.backup_passes;
                if (seat == 1-hero && forest.cap) {
                    work.action_updates += 6;
                    for (int k = 0; k < 6; ++k) average_follow[k] += w*follow[k];
                    update_gadget(forest, hero, {values.data(), forest.roots.size()}, retain, forecast, follow, gadget);
                }
                at_half_round(s, seat, retain, forecast, w, work);
            }
            average_policy(s.average, s.p, game_.counts(), width, s.average_policy);
            // The final growth still consumes its recorded work and RNG, but its new
            // leaf does not affect the iteration-averaged readout.
            auto [visits, expanded] = sog_grow(game_, std::span<const Ctx>(forest.roots),
                               [&](std::size_t k, int seat) { return expansion_entry[k][seat]; },
                               s.active.data(), s.average_policy.data(), s.prior.data(), s.pooled_q.data(),
                               s.pooled_mass.data(), s.visits.data(), exploration, draw);
            work.expansion_visits += visits;
            if (trace) trace->expansions.push_back(expanded);
            if (t == budget && expanded >= 0) s.active[expanded] = false;
        }
        if (forest.cap) {
            for (int i = 0; i < 6; i += 2) {
                const double mass = average_follow[i] + average_follow[i+1];
                if (mass > 0.) {
                    follow[i] = average_follow[i]/mass;
                    follow[i+1] = average_follow[i+1]/mass;
                }
            }
        }
        for (std::size_t k = 0; k < forest.roots.size(); ++k)
            entry[k] = follow_reach(forest, k, hero, follow);
        pass<false>(network, s, forest, entry.data(), o, hero, s.average_policy, 0., total_weight,
                    &pending, values.data(), work, source, root_belief, [](int, const Factors&) {});
        if constexpr (Actor) {
            auto add = [&](const Ctx& ctx, SeatPair reach) {
                const int obs = game_.observation(ctx);
                local->reached.push_back({ctx.path, reach, s.cap_terms[obs][deal(ctx)]/total_weight});
            };
            for (std::size_t k = 0; k < forest.roots.size(); ++k) add(forest.roots[k], entry[k]);
            for (std::size_t child = 0; child < pending.size(); ++child) {
                const auto& next = pending[child];
                for (std::size_t k = 0; k < next.roots.size(); ++k) add(next.roots[k], next.entry[k]);
                if (next.cap) local->handoffs.push_back({static_cast<int>(child), next.entry, *next.cap});
            }
        }
    }

    void at_half_round(Scratch& s, int seat, double retain, double forecast, double weight, SoGWork& work) const {
        for (std::size_t i = 0; i < game_.rows(); ++i) if (game_.seats()[i] == seat) {
            s.pooled_mass[i] = s.mass[i];
            std::copy_n(s.q.data() + width*i, width, s.pooled_q.data() + width*i);
        }
        work.action_updates += sog_advance(game_, s.own, seat, retain, forecast, weight,
                                           s.q.data(), s.p.data(), s.regret.data(), s.average.data());
    }

    static void average_policy(const std::vector<double>& a, const std::vector<double>& fallback,
                               std::span<const std::int64_t> counts, int stride, std::vector<double>& result) {
        result = fallback;
        for (std::size_t i = 0; i < counts.size(); ++i) {
            const double mass = pairwise_sum(a.data() + stride*i, static_cast<std::size_t>(counts[i]));
            if (mass > 0.)
                for (int k = 0; k < counts[i]; ++k) result[stride*i+k] = a[stride*i+k]/mass;
        }
    }

    Game game_;
    int first_ = 0;
    std::vector<int> parent_, breadth_, action_;
    std::vector<std::vector<int>> children_;
    std::vector<Rows> rows_;
    std::vector<int> seats_;
    std::vector<double> uniform_;
};

} // namespace negamix
