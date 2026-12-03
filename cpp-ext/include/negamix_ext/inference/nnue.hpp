// SPDX-License-Identifier: BSL-1.0
// Native float64 inference of NegamixNNUE (training/negamix_nnue.py), with feature-transformer accumulators maintained
// incrementally along public parent edges (child = parent + added - removed feature rows, per perspective), as the S0
// adapter's NumPy path (native_s0_driver.IncrementalNNUE). Valid for performance comparisons of the inference step;
// correctness certification uses the verified NumPy path, and this one is tested against it. The belief head is not
// held: with explicit ranges the forward never reads it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace negamix::ext::inference {

struct Dense {
    std::size_t out = 0, in = 0;
    std::vector<double> weight;  // [out, in], row-major (torch Linear)
    std::vector<double> bias;    // [out]

    void apply(const double* x, double* y) const noexcept {
        for (std::size_t o = 0; o < out; ++o) {
            const double* w = weight.data() + o * in;
            double s = 0.;
            for (std::size_t i = 0; i < in; ++i) s += w[i] * x[i];
            y[o] = s + bias[o];
        }
    }
};

inline double crelu(double x) noexcept { return std::clamp(x, 0., 1.); }

class Nnue {
public:
    // transform: [features, acc]; bags: indices/offsets of 2 bags per public state (perspective 0, 1); parent: public
    // parent per state (-1 at a root); depth: public depth per state (parents strictly shallower).
    Nnue(std::size_t features, std::size_t acc, std::vector<double> transform, std::vector<double> transform_bias,
         Dense shared, Dense strategic, Dense value, Dense policy, int types, int actions, bool joint_input,
         bool independent, std::span<const std::int64_t> indices, std::span<const std::int64_t> offsets,
         std::span<const std::int64_t> parent, std::span<const std::int64_t> depth)
        : acc_(acc), types_(types), actions_(actions), joint_(joint_input), independent_(independent),
          transform_(std::move(transform)), bias_(std::move(transform_bias)), shared_(std::move(shared)),
          strategic_(std::move(strategic)), value_(std::move(value)), policy_(std::move(policy)) {
        const std::size_t n = parent.size();
        if (offsets.size() != 2 * n + 1) throw std::invalid_argument("two feature bags per public state are required");
        if (transform_.size() != features * acc_) throw std::invalid_argument("transform shape");
        accumulators_.assign(n * 2 * acc_, 0.);
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return depth[a] < depth[b]; });
        for (const auto o : order) {
            const auto p = parent[o];
            for (std::size_t s = 0; s < 2; ++s) {
                double* a = accumulators_.data() + (o * 2 + s) * acc_;
                const auto bag = sorted(indices, offsets, 2 * o + s);
                if (p < 0) {
                    std::copy(bias_.begin(), bias_.end(), a);
                    for (const auto f : bag) add(a, f, 1.);
                    continue;
                }
                const double* from = accumulators_.data() + (static_cast<std::size_t>(p) * 2 + s) * acc_;
                std::copy(from, from + acc_, a);
                const auto prev = sorted(indices, offsets, 2 * static_cast<std::size_t>(p) + s);
                // multiset differences, in the NumPy path's order: all added rows, then all removed rows
                std::vector<std::int64_t> added, removed;
                difference(bag, prev, added);
                difference(prev, bag, removed);
                std::vector<double> plus(acc_, 0.), minus(acc_, 0.);
                for (const auto f : added) add(plus.data(), f, 1.);
                for (const auto f : removed) add(minus.data(), f, 1.);
                for (std::size_t k = 0; k < acc_; ++k) a[k] = a[k] + plus[k] - minus[k];
                updates_ += added.size() + removed.size();
            }
        }
    }

    std::span<const double> accumulators() const noexcept { return accumulators_; }
    std::uint64_t updates() const noexcept { return updates_; }
    std::size_t parameter_bytes() const noexcept {
        auto d = [](const Dense& x) { return (x.weight.size() + x.bias.size()) * sizeof(double); };
        return (transform_.size() + bias_.size()) * sizeof(double) + d(shared_) + d(strategic_) + d(value_) + d(policy_);
    }
    std::size_t workspace_bytes() const noexcept {
        return (2 * acc_ + shared_.out + strategic_.in + strategic_.out + value_.out + policy_.out +
                static_cast<std::size_t>(2 * types_)) * sizeof(double);
    }

    // One public state: ranges [2, T]; compat [T, T] (joint) or c0 [T] + c1 [T] (independent); type mask [2, T];
    // legal [A]. Outputs values [2, T] and policy [2, T, A].
    void forward(std::size_t o, const double* ranges, const double* compat, const double* c0, const double* c1,
                 const std::uint8_t* type_mask, const std::uint8_t* legal, double* values, double* policy) const {
        const std::size_t T = static_cast<std::size_t>(types_), A = static_cast<std::size_t>(actions_);
        std::vector<double> x(2 * acc_), h(shared_.out), in(strategic_.in), z(strategic_.out), logits(policy_.out);
        const double* a = accumulators_.data() + o * 2 * acc_;
        for (std::size_t k = 0; k < 2 * acc_; ++k) x[k] = crelu(a[k]);
        shared_.apply(x.data(), h.data());
        for (auto& v : h) v = crelu(v);
        std::copy(h.begin(), h.end(), in.begin());
        double r[2][256];
        if (T > 256) throw std::invalid_argument("at most 256 types");
        for (std::size_t s = 0; s < 2; ++s) {
            double total = 0.;
            for (std::size_t t = 0; t < T; ++t) total += (r[s][t] = ranges[s * T + t] * (type_mask[s * T + t] ? 1. : 0.));
            const double z0 = total > 0. ? total : 1.;
            for (std::size_t t = 0; t < T; ++t) in[h.size() + s * T + t] = r[s][t] = r[s][t] / z0;
        }
        if (joint_) {
            double* joint = in.data() + h.size() + 2 * T;
            if (independent_) {
                double m0[256], m1[256], t0 = 0., t1 = 0.;
                for (std::size_t t = 0; t < T; ++t) t0 += (m0[t] = c0[t] * r[0][t]);
                for (std::size_t t = 0; t < T; ++t) t1 += (m1[t] = c1[t] * r[1][t]);
                const bool impossible = t0 <= 0. || t1 <= 0.;
                for (std::size_t i = 0; i < T; ++i)
                    for (std::size_t j = 0; j < T; ++j)
                        joint[i * T + j] = impossible ? 0. : (m0[i] / (t0 > 0. ? t0 : 1.)) * (m1[j] / (t1 > 0. ? t1 : 1.));
            } else {
                double total = 0.;
                for (std::size_t i = 0; i < T; ++i)
                    for (std::size_t j = 0; j < T; ++j) total += (joint[i * T + j] = compat[i * T + j] * r[0][i] * r[1][j]);
                const double zt = total > 0. ? total : 1.;
                for (std::size_t k = 0; k < T * T; ++k) joint[k] /= zt;
            }
        }
        strategic_.apply(in.data(), z.data());
        for (auto& v : z) v = crelu(v);
        value_.apply(z.data(), values);
        policy_.apply(z.data(), logits.data());
        bool any = false;
        for (std::size_t k = 0; k < A; ++k) any |= legal[k] != 0;
        for (std::size_t row = 0; row < 2 * T; ++row) {
            const double* l = logits.data() + row * A;
            double* p = policy + row * A;
            if (!any) {
                std::fill(p, p + A, 0.);
                continue;
            }
            double top = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < A; ++k)
                if (legal[k]) top = std::max(top, l[k]);
            double sum = 0.;
            for (std::size_t k = 0; k < A; ++k) sum += (p[k] = legal[k] ? std::exp(l[k] - top) : 0.);
            for (std::size_t k = 0; k < A; ++k) p[k] = legal[k] ? p[k] / sum : 0.;
        }
    }

private:
    static std::vector<std::int64_t> sorted(std::span<const std::int64_t> idx, std::span<const std::int64_t> off,
                                            std::size_t bag) {
        std::vector<std::int64_t> v(idx.begin() + off[bag], idx.begin() + off[bag + 1]);
        std::sort(v.begin(), v.end());
        return v;
    }
    static void difference(const std::vector<std::int64_t>& a, const std::vector<std::int64_t>& b,
                           std::vector<std::int64_t>& out) {
        std::size_t j = 0;
        for (const auto x : a) {
            while (j < b.size() && b[j] < x) ++j;
            if (j < b.size() && b[j] == x) ++j;
            else out.push_back(x);
        }
    }
    void add(double* a, std::int64_t f, double sign) const noexcept {
        const double* w = transform_.data() + static_cast<std::size_t>(f) * acc_;
        for (std::size_t k = 0; k < acc_; ++k) a[k] += sign * w[k];
    }

    std::size_t acc_;
    int types_, actions_;
    bool joint_, independent_;
    std::vector<double> transform_, bias_;
    Dense shared_, strategic_, value_, policy_;
    std::vector<double> accumulators_;
    std::uint64_t updates_ = 0;
};

}  // namespace negamix::ext::inference
