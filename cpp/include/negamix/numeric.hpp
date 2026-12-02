// SPDX-License-Identifier: BSL-1.0
// Arithmetic primitives that reproduce the Python specification bit for bit.
//
// * numba lowers `float ** int` (non-literal exponent) to exponentiation by squaring
//   (numba/cpython/numbers.py: int_power_impl); `int_power` is that loop.
// * numba lowers the builtin `max(a, b)` to `b if b > a else a`; `numba_max` is that select.
// * NumPy reduces a contiguous float64 axis with pairwise summation
//   (numpy/_core/src/umath/loops_utils.h.src: pairwise_sum, PW_BLOCKSIZE = 128, eight
//   accumulators); `pairwise_sum` is that recursion. Strided (non-innermost) axes are reduced
//   sequentially in index order, which callers write as plain loops.
#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace negamix {

inline double int_power(double a, std::int64_t b) noexcept {
    double r = 1.;
    bool invert = false;
    std::int64_t exp = b;
    if (b < 0) {
        invert = true;
        exp = -b;
    }
    if (exp > 0x10000) return std::pow(a, static_cast<double>(b));
    while (exp != 0) {
        if (exp & 1) r *= a;
        exp >>= 1;
        a *= a;
    }
    return invert ? 1.0 / r : r;
}

// `b if b > a else a` as a branch-free select on the bit patterns. Written as a ternary, MSVC /O2 lowers it to
// maxsd, which returns its second operand on ties, so max(0., -0.) would become -0. (a sign-of-zero, i.e.
// bitwise-parity, difference). The comparison keeps numba's semantics for ties and NaN.
inline double numba_max(double a, double b) noexcept {
    const std::uint64_t mask = std::uint64_t{0} - static_cast<std::uint64_t>(b > a);
    const auto ua = std::bit_cast<std::uint64_t>(a), ub = std::bit_cast<std::uint64_t>(b);
    return std::bit_cast<double>((ub & mask) | (ua & ~mask));
}

inline double pairwise_sum(const double* a, std::size_t n, std::ptrdiff_t stride = 1) noexcept {
    if (n < 8) {
        double res = 0.;
        for (std::size_t i = 0; i < n; ++i) res += a[static_cast<std::ptrdiff_t>(i) * stride];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j * stride];
        std::size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[static_cast<std::ptrdiff_t>(i + j) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[static_cast<std::ptrdiff_t>(i) * stride];
        return res;
    }
    std::size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2, stride) +
           pairwise_sum(a + static_cast<std::ptrdiff_t>(n2) * stride, n - n2, stride);
}

// generic_neural_tree.policy: clip at zero and normalize each row, uniform when the mass is zero.
inline void normalize_policy(const double* scores, double* out, const std::int64_t* counts,
                             std::size_t rows, std::size_t width) noexcept {
    for (std::size_t i = 0; i < rows; ++i) {
        const double* s = scores + i * width;
        double* p = out + i * width;
        for (std::size_t a = 0; a < width; ++a) p[a] = 0.;
        const auto n = static_cast<std::size_t>(counts[i]);
        double total = 0.;
        for (std::size_t a = 0; a < n; ++a) {
            p[a] = numba_max(0., s[a]);
            total += p[a];
        }
        if (total > 0.)
            for (std::size_t a = 0; a < n; ++a) p[a] /= total;
        else
            for (std::size_t a = 0; a < n; ++a) p[a] = 1. / static_cast<double>(n);
    }
}

}  // namespace negamix
