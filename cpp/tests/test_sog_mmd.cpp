// SPDX-License-Identifier: BSL-1.0
#include <array>
#include "check.hpp"
#include "negamix/sog_mmd.hpp"

int main() {
    using namespace negamix;
    const std::array<double, 3> q{.7, -.2, .3}, shift{4.7, 3.8, 4.3}, scaled{70., -20., 30.};
    std::array<double, 3> z{}, mag{}, p{}, za{}, ma{}, pa{}, zb{}, mb{}, pb{};
    mmd_row({}, q, .4, z, mag, p);
    mmd_row({}, shift, .4, za, ma, pa);
    mmd_row({.002, 50., .05}, scaled, .4, zb, mb, pb);
    CHECK(std::abs(z[0]-z[1]-.2*(q[0]-q[1])/(.4*1.1)) < 1e-14);
    CHECK(std::abs(p[0]+p[1]+p[2]-1.) < 1e-14);
    for (int k = 0; k < 3; ++k) {
        CHECK(std::abs(mag[k]-.05*z[k]) < 1e-14);
        CHECK(std::abs(p[k]-pa[k]) < 1e-14);
        CHECK(std::abs(p[k]-pb[k]) < 1e-14);
    }
    za.fill(0.);
    ma.fill(0.);
    mmd_row({}, q, 0., za, ma, pa);
    for (int k = 0; k < 3; ++k) CHECK(pa[k] == 1./3.);
}
