// SPDX-License-Identifier: BSL-1.0
// Magnetic mirror descent: closed form on a single simplex, regularized fixed point and its dual,
// procedural = materialized trajectories, perturbed best response, finite log-space iterates.
#include <cmath>
#include <vector>

#include "check.hpp"
#include "negamix/negamix.hpp"

using namespace negamix;

namespace {

struct State {
    std::vector<double> p, lp, m, lm, avg, q;
    MmdView view(std::size_t rows, std::size_t width, bool tremble) {
        return {p.data(), lp.data(), m.data(), lm.data(), avg.data(), tremble ? q.data() : nullptr, nullptr, rows,
                width};
    }
};

template <class G>
State start(const G& game, std::uint64_t seed) {
    const std::size_t w = static_cast<std::size_t>(game.width());
    State s;
    s.p = random_policy(game.counts(), w, seed);
    s.q = random_policy(game.counts(), w, seed + 1);
    s.m.assign(s.p.size(), 0.);
    for (std::size_t i = 0; i < game.rows(); ++i)
        for (std::int64_t a = 0; a < game.counts()[i]; ++a)
            s.m[i * w + static_cast<std::size_t>(a)] = 1. / static_cast<double>(game.counts()[i]);
    for (std::size_t k = 0; k < s.p.size(); ++k) {   // interior start: mix away the exact zeros
        s.p[k] = .5 * s.p[k] + .5 * s.m[k];
        s.q[k] = .5 * s.q[k] + .5 * s.m[k];
    }
    s.lp.resize(s.p.size());
    s.lm.resize(s.p.size());
    for (std::size_t k = 0; k < s.p.size(); ++k) {
        s.lp[k] = s.p[k] > 0. ? std::log(s.p[k]) : 0.;
        s.lm[k] = s.m[k] > 0. ? std::log(s.m[k]) : 0.;
    }
    s.avg.assign(s.p.size(), 0.);
    return s;
}

}  // namespace

int main() {
    // Single simplex (RPS): dilated step = pi_t rho^{alpha eta} e^{eta q} to the power 1/(1 + alpha eta).
    {
        ImplicitGame game(games::Matrix("perturbed"));
        Materialized<games::Matrix> tr(game);
        Mmd mmd(tr);
        State s = start(game, 3);
        const State s0 = s;
        MmdConfig cfg;
        cfg.eta = .7;
        cfg.alpha = .3;
        mmd.advance(s.view(game.rows(), 3, false), cfg, 0, 1);
        const double beta = 1. + cfg.alpha * cfg.eta;
        for (int seat = 0; seat < 2; ++seat) {
            tr.seat_values(s0.p.data(), seat);
            for (std::size_t i = 0; i < game.rows(); ++i) {
                if (game.seats()[i] != seat) continue;
                double z[3], total = 0.;
                for (std::size_t a = 0; a < 3; ++a) {
                    z[a] = std::exp((s0.lp[i * 3 + a] + cfg.alpha * cfg.eta * s0.lm[i * 3 + a] +
                                     cfg.eta * tr.workspace().q[i * 3 + a]) / beta);
                    total += z[a];
                }
                for (std::size_t a = 0; a < 3; ++a) CHECK(std::abs(s.p[i * 3 + a] - z[a] / total) < 1e-14);
            }
        }
    }
    // Leduc: procedural and materialized MMD trajectories are bitwise identical; regularized dual agrees;
    // perturbed best response with eps = 0 is the original best response.
    {
        ImplicitGame game(games::Leduc{});
        Materialized<games::Leduc> mat(game);
        Procedural<games::Leduc> pro(game);
        Mmd mm(mat);
        Mmd mp(pro);
        const std::size_t w = static_cast<std::size_t>(game.width());
        for (int mirror = 0; mirror < 2; ++mirror)
            for (int feedback = 0; feedback < 3; ++feedback) {
                MmdConfig cfg;
                cfg.mirror = static_cast<Mirror>(mirror);
                cfg.feedback = static_cast<Feedback>(feedback);
                cfg.eta = 1.;
                cfg.alpha = .02;
                cfg.eps = .01;
                cfg.magnet = MagnetRule::copy;
                cfg.magnet_every = 5;
                State a = start(game, 11), b = start(game, 11);
                mm.advance(a.view(game.rows(), w, true), cfg, 0, 25);
                mp.advance(b.view(game.rows(), w, true), cfg, 0, 25);
                CHECK(bitwise_equal(a.p, b.p) && bitwise_equal(a.lp, b.lp) && bitwise_equal(a.m, b.m) &&
                      bitwise_equal(a.avg, b.avg));
                for (double x : a.p) CHECK(std::isfinite(x));
                const Regularized r = mm.regularized(a.view(game.rows(), w, true), .02, cfg);
                CHECK(std::abs(r.best[0] - r.best_dual[0]) < 1e-12 && std::abs(r.best[1] - r.best_dual[1]) < 1e-12);
                CHECK(r.gap > -1e-12);
            }
        State s = start(game, 21);
        const auto br = mat.best_responses(s.p.data());
        const auto pbr = mm.perturbed_best_responses(s.p.data(), 0., nullptr);
        CHECK(br[0] == pbr[0] && br[1] == pbr[1]);
        // Fixed magnet: the dilated entropy iterate reaches the regularized saddle point.
        MmdConfig cfg;
        cfg.eta = .5;
        cfg.alpha = .05;
        State f = start(game, 31);
        mm.advance(f.view(game.rows(), w, false), cfg, 0, 3000);
        CHECK(std::abs(mm.regularized(f.view(game.rows(), w, false), .05, cfg).gap) < 1e-12);
    }
    return 0;
}
