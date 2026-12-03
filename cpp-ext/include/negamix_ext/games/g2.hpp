// SPDX-License-Identifier: BSL-1.0
// Fixture G2 of the C5 follow-ups (PR #95, research/c-series d6465c6, docs/c5-followups.md section 1.6 and section 4 F1;
// research/c_series/c5/c5_cross.py, class G2, seed 3) as native game rules, written independently from the spec:
//   chance: seat-0 type X and seat-1 type Y in {0, 1} with prior c[X][Y] (numpy default_rng(3).dirichlet(ones(4)));
//   trunk: seat 0 plays a1 (sees X), then seat 1 plays a2 (sees Y and a1);
//   boundary public state (a1, a2) after two public decisions (horizon d2: four boundary states);
//   continuation: seat 0 plays c1 (sees X, a1, a2), then seat 1 plays c2 (sees Y, a1, a2, c1);
//   payoff u[X][Y][a1][a2][c1][c2] to seat 0 (the same rng, uniform on [-2, 2], rounded to 2 decimals); units 1.
// The parameters are the exact doubles of that generator (hex literals); training/test_c5_cross.py regenerates them.
#pragma once

#include <array>
#include <cstdint>

#include <negamix/rules.hpp>

namespace negamix::ext::games {

class G2 {
public:
    struct State {
        std::int8_t actor;
        std::int8_t depth;  // decisions taken
        std::int8_t x, y;   // private types, -1 unknown (public discovery)
        std::int8_t a[4];   // a1, a2, c1, c2
        double payoff;
    };
    static constexpr std::size_t max_edges = 4;
    static constexpr BeliefModel belief = BeliefModel::joint;
    static constexpr std::array<double, 4> prior = {0x1.b7b2cfa83ffc6p-6, 0x1.85566179d20cbp-4, 0x1.5d99308208234p-2, 0x1.12cb05127facfp-1};
    static constexpr std::array<double, 64> utility = {
        -0x1.9eb851eb851ecp+0, -0x1.147ae147ae148p-2, -0x1.47ae147ae147bp-4, -0x1.5c28f5c28f5c3p+0, 0x1.e147ae147ae14p-1, -0x1.8cccccccccccdp+0, -0x1.c28f5c28f5c29p-2, 0x1.1eb851eb851ecp-4,
        -0x1.1eb851eb851ecp-2, 0x1.6666666666666p-2, 0x1.e666666666666p-1, 0x1.d47ae147ae148p+0, -0x1.b851eb851eb85p-1, 0x1.2e147ae147ae1p-1, 0x1.8f5c28f5c28f6p-1, -0x1.a8f5c28f5c28fp-1,
        -0x1.fd70a3d70a3d7p+0, 0x1.e3d70a3d70a3dp+0, -0x1.9eb851eb851ecp-1, -0x1.7ae147ae147aep-1, 0x1.91eb851eb851fp+0, 0x1.5c28f5c28f5c3p-2, -0x1.c28f5c28f5c29p-4, 0x1.170a3d70a3d71p+0,
        -0x1.e147ae147ae14p+0, 0x1.a8f5c28f5c28fp-1, -0x1.0000000000000p-1, -0x1.a3d70a3d70a3dp+0, 0x1.47ae147ae147bp-1, 0x1.bae147ae147aep+0, -0x1.2b851eb851eb8p+0, 0x1.0a3d70a3d70a4p-1,
        -0x1.9eb851eb851ecp-1, 0x1.f0a3d70a3d70ap-1, 0x1.c7ae147ae147bp-1, -0x1.2147ae147ae14p+0, 0x1.51eb851eb851fp+0, 0x1.428f5c28f5c29p-1, 0x1.75c28f5c28f5cp-1, 0x1.47ae147ae147bp+0,
        -0x1.28f5c28f5c28fp-2, 0x1.07ae147ae147bp+0, 0x1.828f5c28f5c29p+0, -0x1.970a3d70a3d71p+0, 0x1.6666666666666p+0, -0x1.ae147ae147ae1p-2, -0x1.47ae147ae147bp-4, -0x1.68f5c28f5c28fp+0,
        0x1.947ae147ae148p-1, -0x1.a8f5c28f5c28fp-1, 0x1.7ae147ae147aep+0, -0x1.ccccccccccccdp-1, 0x1.0000000000000p-2, -0x1.999999999999ap-2, 0x1.ccccccccccccdp-2, -0x1.35c28f5c28f5cp+0,
        -0x1.47ae147ae147bp+0, 0x1.fae147ae147aep-1, 0x1.028f5c28f5c29p+0, 0x1.147ae147ae148p-2, 0x1.ae147ae147ae1p+0, -0x1.2e147ae147ae1p+0, 0x1.6666666666666p+0, -0x1.51eb851eb851fp+0};

    State root() const noexcept { return {chance_actor, 0, -1, -1, {-1, -1, -1, -1}, 0.}; }
    static int actor(const State& s) noexcept { return s.actor; }
    static double payoff(const State& s) noexcept { return s.payoff; }
    static int channel(const State& s, int seat) noexcept { return seat == 0 ? (s.x < 0 ? 0 : s.x) : (s.y < 0 ? 0 : s.y); }
    double units() const noexcept { return 1.; }
    int symbols() const noexcept { return 2; }
    int channels() const noexcept { return 2; }
    std::uint64_t path_radix() const noexcept { return 8; }

    void expand(const State& s, EdgeBuffer<G2>& out, bool public_only) const noexcept {
        if (s.actor == terminal_actor) return;
        if (s.actor == chance_actor) {
            if (public_only) {
                out.push_back({1., State{0, 0, -1, -1, {-1, -1, -1, -1}, 0.}, no_symbol});
                return;
            }
            for (std::int8_t x = 0; x < 2; ++x)
                for (std::int8_t y = 0; y < 2; ++y)
                    out.push_back({prior[static_cast<std::size_t>(2 * x + y)], State{0, 0, x, y, {-1, -1, -1, -1}, 0.}, no_symbol});
            return;
        }
        for (std::int8_t a = 0; a < 2; ++a) {
            State c = s;
            c.a[s.depth] = a;
            c.depth = static_cast<std::int8_t>(s.depth + 1);
            if (c.depth == 4) {
                c.actor = terminal_actor;
                c.payoff = public_only ? 0. : utility[index(c)];
            } else {
                c.actor = static_cast<std::int8_t>(c.depth % 2);
            }
            out.push_back({1., c, a});
        }
    }

private:
    static std::size_t index(const State& s) noexcept {
        std::size_t k = static_cast<std::size_t>(s.x);
        k = 2 * k + static_cast<std::size_t>(s.y);
        for (int d = 0; d < 4; ++d) k = 2 * k + static_cast<std::size_t>(s.a[d]);
        return k;
    }
};

}  // namespace negamix::ext::games
