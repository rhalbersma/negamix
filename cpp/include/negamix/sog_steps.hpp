// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <algorithm>
#include <limits>
#include <span>

#include "implicit_game.hpp"
#include "numeric.hpp"

namespace negamix {

template<GameRules R>
typename ImplicitGame<R>::Ctx sog_context(const ImplicitGame<R>& game, std::uint64_t path) {
    const auto radix = game.rules().path_radix();
    std::vector<int> slots;
    for (; path != 0; path /= radix) {
        const int a = static_cast<int>(path % radix) - 1;
        if (a < 0) throw std::invalid_argument("invalid history coordinate");
        slots.push_back(a);
    }
    auto ctx = game.root();
    for (auto it = slots.rbegin(); it != slots.rend(); ++it) {
        EdgeBuffer<R> edges;
        game.expand(ctx, edges);
        if (static_cast<std::size_t>(*it) >= edges.size())
            throw std::invalid_argument("invalid history coordinate");
        const int actor = R::actor(ctx.state);
        ctx = game.child(ctx, *it, edges[*it], actor, actor >= 0 ? game.info(ctx) : -1);
    }
    return ctx;
}


template<class Game>
int sog_advance(const Game& game, std::span<const double> own, int seat,
                double retain, double forecast, double weight, const double* value,
                double* p, double* r, double* av) {
    const auto rows = game.rows();
    const auto width = static_cast<std::size_t>(game.width());
    int updated = 0;
    for (std::size_t row = 0; row < rows; ++row) {
        if (game.seats()[row] != seat || own[row] < 0.) continue;
        const auto n = game.counts()[row];
        const auto offset = row * width;
        double baseline = 0.;
        const double scale = weight * own[row];
        for (std::int64_t a = 0; a < n; ++a) {
            const auto k = offset + a;
            baseline += p[k] * value[k];
            av[k] += scale * p[k];
        }
        double sum = 0.;
        for (std::int64_t a = 0; a < n; ++a) {
            const auto k = offset + a;
            const double gain = value[k] - baseline;
            r[k] = std::max(0., retain * r[k] + gain);
            p[k] = std::max(0., forecast * r[k] + gain);
            sum += p[k];
        }
        for (std::int64_t a = 0; a < n; ++a)
            p[offset + a] = sum > 0. ? p[offset + a] / sum : 1. / static_cast<double>(n);
        updated += static_cast<int>(n);
    }
    return updated;
}

template<GameRules R, class Flag, class Entry, class Draw>
std::pair<int, int> sog_grow(const ImplicitGame<R>& game,
                             std::span<const typename ImplicitGame<R>::Ctx> roots,
                             Entry entry, Flag* flags, const double* p, const double* u,
                             const double* values, const double* m, double* counts,
                             double exploration, Draw draw) {
    const auto width = static_cast<std::size_t>(game.width());
        const auto sample = [&](const double* probabilities, std::size_t n, double total) {
            double z = draw() * total;
            std::size_t j = 0;
            while (j + 1 < n && z >= probabilities[j]) z -= probabilities[j++];
            return j;
        };
        std::array<double, R::max_edges> joint;
        for (std::size_t i = 0; i < roots.size(); ++i)
            joint[i] = roots[i].chance * entry(i, 0) * entry(i, 1);
        const double total = pairwise_sum(joint.data(), roots.size());
        if (total <= 0.) return {0, -1};
        auto ctx = roots[sample(joint.data(), roots.size(), total)];
        int work = 1;
        while (R::actor(ctx.state) != terminal_actor) {
            const int actor = R::actor(ctx.state);
            const int o = game.observation(ctx);
            if (actor >= 0 && !flags[o]) {
                flags[o] = true;
                return {work, o};
            }
            EdgeBuffer<R> edges;
            game.expand(ctx, edges);
            const auto n = edges.size();
            const auto info = actor >= 0 ? game.info(ctx) : -1;
            std::size_t a;
            if (actor == chance_actor) {
                std::array<double, R::max_edges> chances;
                for (std::size_t k = 0; k < n; ++k)
                    chances[k] = game.child(ctx, static_cast<int>(k), edges[k], actor, info).chance;
                a = sample(chances.data(), n, ctx.chance);
            } else {
                const auto offset = info * width;
                if (draw() < .5) {
                    double best = -std::numeric_limits<double>::infinity();
                    const double scale = exploration * std::sqrt(pairwise_sum(counts + offset, n) + 1.);
                    a = 0;
                    for (std::size_t k = 0; k < n; ++k) {
                        const double value = m[info] > 0. ? values[offset + k] / m[info] : 0.;
                        const double offer = value + scale * u[offset + k] / (1. + counts[offset + k]);
                        if (offer > best) { best = offer; a = k; }
                    }
                } else {
                    a = sample(p + offset, n, 1.);
                }
                counts[offset + a] += 1.;
            }
            ctx = game.child(ctx, static_cast<int>(a), edges[a], actor, info);
            ++work;
        }
        return {work, -1};
}

}  // namespace negamix
