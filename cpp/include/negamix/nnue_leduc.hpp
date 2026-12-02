// SPDX-License-Identifier: BSL-1.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace negamix {

// Frozen FP64 three-head W64 Leduc network.
// Public feature deltas never depend on private ranks or realization reach.
class LeducNNUE {
public:
    enum class Belief { exact, learned };

    using Ranges = std::array<double, 6>;
    using Policy = std::array<double, 9>;
    struct Output { Ranges values; Policy policy; };

    static constexpr int accumulator_width = 256;
    static constexpr int hidden_width = 64;
    static constexpr int strategic_width = hidden_width + 6 + 9;

    struct Weights {
        std::vector<double> transform;
        std::array<double, accumulator_width> transform_bias;
        std::array<double, hidden_width * 2 * accumulator_width> shared;
        std::array<double, hidden_width> shared_bias;
        std::array<double, hidden_width * strategic_width> strategic;
        std::array<double, hidden_width> strategic_bias;
        std::array<double, 6 * hidden_width> value;
        Ranges value_bias;
        std::array<double, 18 * hidden_width> policy;
        std::array<double, 18> policy_bias;
        std::array<double, 6 * hidden_width> belief;
        Ranges belief_bias;
    };

    struct PublicInput {
        int parent;
        int actor;
        int actions;
        std::array<std::vector<int>, 2> added, removed;
        std::array<double, 9> chance;
    };

    LeducNNUE(Weights&& weights, std::vector<PublicInput> public_inputs, double scale)
        : weights_(std::move(weights)), observations_(std::move(public_inputs)), cache_(observations_.size()),
          scale_(scale) {
        if (weights_.transform.size() % accumulator_width != 0 || !std::isfinite(scale_) || scale_ <= 0.)
            throw std::invalid_argument("invalid NNUE embedding or payoff scale");
        const auto embeddings = static_cast<int>(weights_.transform.size() / accumulator_width);
        // The parent relation need not be topologically sorted by observation id.
        std::vector<int> marks(observations_.size(), 0);
        auto validate_parent = [&](auto&& recurse, int i) -> void {
            if (i == -1) return;
            if (i < 0 || static_cast<std::size_t>(i) >= observations_.size() || marks[i] == 1)
                throw std::invalid_argument("invalid NNUE public ancestry");
            if (marks[i] == 2) return;
            marks[i] = 1;
            recurse(recurse, observations_[i].parent);
            marks[i] = 2;
        };
        for (std::size_t o = 0; o < observations_.size(); ++o) {
            validate_parent(validate_parent, static_cast<int>(o));
            const auto& input = observations_[o];
            if (input.actor < 0 || input.actor > 1 || input.actions < 1 || input.actions > 3)
                throw std::invalid_argument("invalid NNUE public action layout");
            for (const auto* changes : {&input.added, &input.removed})
                for (const auto& bag : *changes)
                    for (int id : bag)
                        if (id < 0 || id >= embeddings) throw std::invalid_argument("invalid feature index");
        }
    }

    Output infer(std::size_t obs, const Ranges& raw, Belief source = Belief::exact) {
        const auto& pub = observations_.at(obs);
        const auto& h = latent(obs).hidden;
        std::array<double, strategic_width> input;
        std::copy(h.begin(), h.end(), input.begin());
        const auto factors = range_factors(pub, h, raw, source);
        std::copy(factors.begin(), factors.end(), input.begin() + hidden_width);
        auto* r = input.data() + hidden_width;
        auto* joint = r + 6;
        double total = 0.;
        for (int x = 0; x < 3; ++x)
            for (int y = 0; y < 3; ++y) {
                const int i = x * 3 + y;
                joint[i] = pub.chance[i] * r[x] * r[3 + y];
                total += joint[i];
            }
        if (total > 0.) for (int i = 0; i < 9; ++i) joint[i] /= total;
        std::array<double, hidden_width> z;
        for (int i = 0; i < hidden_width; ++i)
            z[i] = clip(linear(input, weights_.strategic.data() + i * strategic_width, weights_.strategic_bias[i]));

        Output out{};
        for (int i = 0; i < 6; ++i)
            out.values[i] = scale_ * linear(z, weights_.value.data() + i * hidden_width, weights_.value_bias[i]);
        for (int type = 0; type < 3; ++type) {
            auto* p = out.policy.data() + type * 3;
            for (int a = 0; a < pub.actions; ++a) {
                const int i = pub.actor * 9 + type * 3 + a;
                p[a] = linear(z, weights_.policy.data() + i * hidden_width, weights_.policy_bias[i]);
            }
            const double max = *std::max_element(p, p + pub.actions);
            double sum = 0.;
            for (int a = 0; a < pub.actions; ++a) {
                p[a] = std::exp(p[a] - max);
                sum += p[a];
            }
            for (int a = 0; a < pub.actions; ++a) p[a] /= sum;
        }
        return out;
    }

    Ranges belief_factors(std::size_t obs) {
        return range_factors(observations_.at(obs), latent(obs).hidden, {}, Belief::learned);
    }

    std::size_t cache_fills() const noexcept { return cache_fills_; }

private:
    struct Cached {
        bool ready = false;
        std::array<double, 2 * accumulator_width> acc{};
        std::array<double, hidden_width> hidden;
    };

    Ranges range_factors(const PublicInput& pub, const std::array<double, hidden_width>& h,
                         const Ranges& raw, Belief source) const {
        Ranges out;
        std::array<bool, 6> possible{};
        for (int x = 0; x < 3; ++x)
            for (int y = 0; y < 3; ++y)
                if (pub.chance[x * 3 + y] > 0.) possible[x] = possible[3 + y] = true;
        for (int seat = 0; seat < 2; ++seat) {
            auto* factor = out.data() + 3 * seat;
            if (source == Belief::learned) {
                double high = -std::numeric_limits<double>::infinity();
                for (int k = 0; k < 3; ++k) {
                    const int i = 3*seat+k;
                    factor[k] = possible[i] ? linear(h, weights_.belief.data() + i*hidden_width,
                                                     weights_.belief_bias[i])
                                            : -std::numeric_limits<double>::infinity();
                    high = std::max(high, factor[k]);
                }
                for (int k = 0; k < 3; ++k)
                    factor[k] = possible[3*seat+k] ? std::exp(factor[k]-high) : 0.;
            } else {
                for (int k = 0; k < 3; ++k) {
                    const int i = 3*seat+k;
                    factor[k] = possible[i] ? raw[i] : 0.;
                }
            }
            double sum = 0.;
            for (int k = 0; k < 3; ++k) sum += factor[k];
            if (sum > 0.) for (int k = 0; k < 3; ++k) factor[k] /= sum;
        }
        return out;
    }

    static double clip(double x) { return std::clamp(x, 0., 1.); }

    template<std::size_t N>
    static double linear(const std::array<double, N>& input, const double* coeff, double bias) {
        double dot = 0.;
        for (std::size_t i = 0; i < N; ++i) dot += coeff[i] * input[i];
        return bias + dot;
    }

    const Cached& latent(std::size_t obs) {
        auto& current = cache_[obs];
        if (current.ready) return current;
        const auto& pub = observations_[obs];
        if (pub.parent >= 0) current.acc = latent(pub.parent).acc;
        for (int seat = 0; seat < 2; ++seat) {
            auto* dst = current.acc.data() + seat * accumulator_width;
            const auto update = [&](const std::vector<int>& ids, double sign) {
                for (int id : ids) {
                    const auto* src = weights_.transform.data() + id * accumulator_width;
                    for (int i = 0; i < accumulator_width; ++i) dst[i] += sign * src[i];
                }
            };
            update(pub.removed[seat], -1.);
            update(pub.added[seat], 1.);
        }
        auto input = current.acc;
        for (std::size_t i = 0; i < input.size(); ++i)
            input[i] = clip(input[i] + weights_.transform_bias[i % accumulator_width]);
        for (int i = 0; i < hidden_width; ++i)
            current.hidden[i] = clip(linear(input, weights_.shared.data() + i * input.size(), weights_.shared_bias[i]));
        current.ready = true;
        ++cache_fills_;
        return current;
    }

    Weights weights_;
    std::vector<PublicInput> observations_;
    std::vector<Cached> cache_;
    double scale_;
    std::size_t cache_fills_ = 0;
};

}  // namespace negamix
