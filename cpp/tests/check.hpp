// SPDX-License-Identifier: BSL-1.0
// Minimal test support for plain CTest executables.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

inline bool bitwise_equal(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

inline bool bitwise_equal(const double* a, const double* b, std::size_t n) {
    return std::memcmp(a, b, n * sizeof(double)) == 0;
}

// Deterministic random policy with exact zeros (splitmix64).
inline std::vector<double> random_policy(const std::vector<std::int64_t>& counts, std::size_t width,
                                         std::uint64_t seed) {
    std::vector<double> p(counts.size() * width, 0.);
    auto next = [&] {
        seed += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<double>((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
    };
    for (std::size_t i = 0; i < counts.size(); ++i) {
        double total = 0.;
        for (std::int64_t a = 0; a < counts[i]; ++a) {
            const double u = next();
            p[i * width + static_cast<std::size_t>(a)] = u < .2 ? 0. : u;
            total += p[i * width + static_cast<std::size_t>(a)];
        }
        if (total == 0.) p[i * width] = total = 1.;
        for (std::int64_t a = 0; a < counts[i]; ++a) p[i * width + static_cast<std::size_t>(a)] /= total;
    }
    return p;
}
