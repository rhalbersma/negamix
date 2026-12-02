// SPDX-License-Identifier: BSL-1.0
// Magnetic mirror descent (MMD) over the procedural or materialized traversals, exact feedback, float64.
//
// Three clearly separated methods share the strategic state:
//
//  * Feedback::dilated (the extensive-form method): MMD in sequence form with a dilated
//    distance-generating function psi(x) = sum_I w_I x_p(I) d(pi_I) (d = negative entropy or half squared
//    norm). One step of seat i,
//        x_{t+1} = argmin_{x in X} eta <-g_t, x> + alpha eta B_psi(x; rho) + B_psi(x; x_t),
//    is solved in closed form bottom-up: with l = -eta g - grad psi(x_t) - alpha eta grad psi(rho) and
//    beta = 1 + alpha eta, every information set I (children first) solves
//        C_I = min_{sigma in Delta_eps} <c_I, sigma> + beta w_I d(pi),   c_I(a) = l(I, a) + sum_{J in C(I,a)} C_J,
//    which for entropy is a log-sum-exp (softmax) and for the Euclidean map a simplex projection. g is the
//    sequence-form utility gradient: terminal payoffs pooled by the seat's last own sequence, weighted by
//    chance and opponent reach (no division by any reach).
//  * Feedback::local_counterfactual (a different method): the per-information-set matrix-game MMD step
//        pi_{t+1}(I) prop. to [pi_t(I) rho(I)^{alpha eta} exp(eta q_cf(I))]^{1/(1+alpha eta)}
//    on raw counterfactual action values q_cf (generic_neural_tree.evaluate), ignoring the dilated structure.
//  * Feedback::local_conditional (a different method; the behavioural form of the MMD paper's EFG
//    experiments): the same local step on conditional action values q_cf / counterfactual mass (rows with
//    zero counterfactual mass get q = 0, so only the magnet acts there).
//
// Perturbed games: the played strategy is sigma = (1 - eps) pi + eps q for a fixed reference q
// (`tremble`), so each local set is Delta_eps = (1 - eps) Delta + eps q. MMD updates the decision
// variable pi with the gradients of the perturbed game: the sequence-form gradient is pooled under the
// opponent's played sigma, and the local prox over Delta_eps reduces to a prox in pi with the chain-rule
// factor (1 - eps). The dilated DGF is defined on the perturbed treeplex through pi = (sigma - eps q)/(1 - eps).
// eps = 0 is the original game (sigma = pi exactly).
//
// Entropy iterates are kept in log space (log_policy is the primary representation; policy = exp).
// Nothing is clamped: probabilities may underflow to zero in `policy` while log_policy stays finite.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include "implicit_game.hpp"
#include "optimizer.hpp"

namespace negamix {

enum class Mirror : int { entropy = 0, euclidean = 1 };
enum class Feedback : int { dilated = 0, local_counterfactual = 1, local_conditional = 2 };
enum class MagnetRule : int { fixed = 0, copy = 1, mix = 2 };

struct MmdConfig {
    Mirror mirror = Mirror::entropy;
    Feedback feedback = Feedback::dilated;
    double eta = 0.1;
    double alpha = 0.;
    double eta_power = 0.;    // eta_t = eta / t^eta_power
    double alpha_power = 0.;  // alpha_t = alpha / t^alpha_power
    bool alternating = false;
    MagnetRule magnet = MagnetRule::fixed;
    std::int64_t magnet_every = 1;  // copy: rho <- pi after every magnet_every-th iteration
    double magnet_rate = 0.;        // mix: rho <- rho^(1-r) pi^r (entropy) or (1-r) rho + r pi (Euclidean)
    double eps = 0.;                // perturbation: sigma = (1 - eps) pi + eps q

    double eta_at(std::int64_t t) const noexcept {
        return eta_power == 0. ? eta : eta / std::pow(static_cast<double>(t), eta_power);
    }
    double alpha_at(std::int64_t t) const noexcept {
        return alpha_power == 0. ? alpha : alpha / std::pow(static_cast<double>(t), alpha_power);
    }
};

// Non-owning row-major [rows x width] arrays of the MMD state.
struct MmdView {
    double* policy;          // pi
    double* log_policy;      // log pi (entropy); unused by the Euclidean mirror map
    double* magnet;          // rho
    double* log_magnet;      // log rho (entropy)
    double* average;         // running sum of the played strategy's realization weights sigma * own reach
    const double* tremble;   // q of the perturbation (may be null when eps = 0)
    const double* weights;   // dilated weights w_I per row (null: all 1)
    std::size_t rows, width;
};

// Euclidean projection onto the probability simplex (sort-based), n <= buffer size.
inline void project_simplex(const double* v, double* out, std::size_t n, double* sorted) noexcept {
    std::copy(v, v + n, sorted);
    std::sort(sorted, sorted + n, std::greater<double>());
    double cumulative = 0., theta = 0.;
    for (std::size_t k = 0; k < n; ++k) {
        cumulative += sorted[k];
        const double t = (cumulative - 1.) / static_cast<double>(k + 1);
        if (sorted[k] - t > 0.) theta = t;
    }
    for (std::size_t a = 0; a < n; ++a) out[a] = std::max(v[a] - theta, 0.);
}

// Regularized (magnet) saddle-point evaluation of a profile.
struct Regularized {
    std::array<double, 2> best{};       // R_i = max_x u_i(x, x_-i) - alpha B(x; rho_i), explicit evaluation
    std::array<double, 2> best_dual{};  // the same from the prox's root cost (closed form)
    std::array<double, 2> divergence{}; // B(x_i; rho_i)
    double value = 0.;                  // u_0 at the played profile
    double gap = 0.;                    // R_0 + R_1 + alpha (B_0 + B_1)
};

template <class Traversal>
class Mmd {
public:
    explicit Mmd(Traversal& traversal) : tr_(&traversal) {
        const auto& game = traversal.game();
        rows_ = game.rows();
        width_ = static_cast<std::size_t>(game.width());
        counts_ = &game.counts();
        seats_ = &game.seats();
        parents_ = &game.parents();
        const std::size_t n = rows_ * width_;
        sigma_.assign(n, 0.);
        grad_.assign(n, 0.);
        psi_t_.assign(n, 0.);
        psi_r_.assign(n, 0.);
        ell_.assign(n, 0.);
        q_[0].assign(n, 0.);
        q_[1].assign(n, 0.);
        star_.assign(n, 0.);
        star_log_.assign(n, 0.);
        xseq_.assign(n, 0.);
        yseq_.assign(n, 0.);
        mass_.assign(rows_, 0.);
        own_.assign(rows_, 0.);
        sorted_.assign(width_, 0.);
        local_.assign(width_, 0.);
    }

    std::uint64_t traversals() const noexcept { return traversals_; }
    void reset_traversals() noexcept { traversals_ = 0; }
    const std::vector<double>& played() const noexcept { return sigma_; }

    // sigma = (1 - eps) pi + eps q on legal actions (sigma = pi bitwise when eps = 0).
    void play(const double* pi, const double* q, double eps, double* out) const noexcept {
        for (std::size_t i = 0; i < rows_; ++i) {
            const auto n = static_cast<std::size_t>((*counts_)[i]);
            for (std::size_t a = 0; a < width_; ++a) {
                const std::size_t k = i * width_ + a;
                out[k] = a >= n ? 0. : eps == 0. ? pi[k] : (1. - eps) * pi[k] + eps * q[k];
            }
        }
    }

    // Own reach of each row (product of the seat's played probabilities along its parent sequence).
    void own_reach(const double* sigma, double* out) const noexcept {
        for (std::size_t i = 0; i < rows_; ++i) {
            const Sequence s = (*parents_)[i];
            out[i] = s.info < 0 ? 1. : out[s.info] * sigma[static_cast<std::size_t>(s.info) * width_ + s.action];
        }
    }

    // Sequence-form vector x_(I,a) = own reach(I) * sigma(a | I).
    void sequences(const double* sigma, double* out) {
        own_reach(sigma, own_.data());
        for (std::size_t i = 0; i < rows_; ++i)
            for (std::size_t a = 0; a < width_; ++a) out[i * width_ + a] = own_[i] * sigma[i * width_ + a];
    }

    // psi(x) = sum_I w_I x_p(I) d(pi_I) over the rows of `seat`.
    double psi_value(int seat, const double* pi, const double* log_pi, Mirror mirror, double eps, const double* q,
                     const double* weights) {
        play(pi, q, eps, sigma_scratch());
        own_reach(scratch_.data(), own_.data());
        double total = 0.;
        for (std::size_t i = 0; i < rows_; ++i) {
            if ((*seats_)[i] != seat) continue;
            total += weight(weights, i) * own_[i] * local_value(i, pi, log_pi, mirror);
        }
        return total;
    }

    // grad psi(x) at x = x(pi) for the sequences of `seat` (other rows untouched):
    //   w_I d'(pi_I)_a / (1 - eps) + sum_{J in C(I,a)} w_J [d(pi_J) - sum_b d'(pi_J)_b sigma_J(b) / (1 - eps)].
    void psi_gradient(int seat, const double* pi, const double* log_pi, Mirror mirror, double eps, const double* q,
                      const double* weights, double* out) {
        play(pi, q, eps, sigma_scratch());
        const double* sigma = scratch_.data();
        const double scale = 1. / (1. - eps);
        for (std::size_t i = 0; i < rows_; ++i) {
            if ((*seats_)[i] != seat) continue;
            const auto n = static_cast<std::size_t>((*counts_)[i]);
            const double wi = weight(weights, i);
            for (std::size_t a = 0; a < width_; ++a) {
                const std::size_t k = i * width_ + a;
                out[k] = a >= n ? 0. : wi * derivative(mirror, pi[k], log_pi ? log_pi[k] : 0.) * scale;
            }
        }
        for (std::size_t j = 0; j < rows_; ++j) {
            if ((*seats_)[j] != seat) continue;
            const Sequence s = (*parents_)[j];
            if (s.info < 0) continue;
            const auto n = static_cast<std::size_t>((*counts_)[j]);
            double inner = 0.;
            for (std::size_t b = 0; b < n; ++b) {
                const std::size_t k = j * width_ + b;
                inner += derivative(mirror, pi[k], log_pi ? log_pi[k] : 0.) * sigma[k];
            }
            out[static_cast<std::size_t>(s.info) * width_ + s.action] +=
                weight(weights, j) * (local_value(j, pi, log_pi, mirror) - inner * scale);
        }
    }

    // argmin_{x in X_eps} <ell, x> + beta psi(x) for `seat` (writes the seat's rows of pi / log pi);
    // returns sum of the root information sets' costs C_I (the optimal objective value).
    double prox(int seat, const double* ell, double beta, Mirror mirror, double eps, const double* q,
                const double* weights, double* pi, double* log_pi) {
        std::copy(ell, ell + rows_ * width_, scratch_c().begin());
        double* c = cost_.data();
        double root = 0.;
        for (std::size_t i = rows_; i-- > 0;) {
            if ((*seats_)[i] != seat) continue;
            const auto n = static_cast<std::size_t>((*counts_)[i]);
            const double bw = beta * weight(weights, i);
            double* ci = c + i * width_;
            double* p = pi + i * width_;
            double value;
            if (mirror == Mirror::entropy) {
                double top = -std::numeric_limits<double>::infinity();
                for (std::size_t a = 0; a < n; ++a) {
                    local_[a] = -(1. - eps) * ci[a] / bw;
                    top = std::max(top, local_[a]);
                }
                double sum = 0.;
                for (std::size_t a = 0; a < n; ++a) sum += std::exp(local_[a] - top);
                const double lse = top + std::log(sum);
                for (std::size_t a = 0; a < n; ++a) {
                    const double lp = local_[a] - lse;
                    log_pi[i * width_ + a] = lp;
                    p[a] = std::exp(lp);
                }
                value = -bw * lse;
            } else {
                for (std::size_t a = 0; a < n; ++a) local_[a] = -(1. - eps) * ci[a] / bw;
                project_simplex(local_.data(), p, n, sorted_.data());
                double linear = 0., square = 0.;
                for (std::size_t a = 0; a < n; ++a) {
                    linear += ci[a] * p[a];
                    square += p[a] * p[a];
                }
                value = (1. - eps) * linear + bw * .5 * square;
            }
            if (eps != 0.) {
                double mean = 0.;
                for (std::size_t a = 0; a < n; ++a) mean += ci[a] * q[i * width_ + a];
                value += eps * mean;
            }
            for (std::size_t a = n; a < width_; ++a) {
                p[a] = 0.;
                if (log_pi && mirror == Mirror::entropy) log_pi[i * width_ + a] = 0.;
            }
            const Sequence s = (*parents_)[i];
            if (s.info < 0) root += value;
            else c[static_cast<std::size_t>(s.info) * width_ + s.action] += value;
        }
        return root;
    }

    // Best responses in the perturbed game (local sets Delta_eps); eps = 0 gives the original game's
    // best_responses (same reduction order).
    std::array<double, 2> perturbed_best_responses(const double* sigma, double eps, const double* q) {
        const auto roots = tr_->sequence_values(sigma, grad_.data());
        ++traversals_;
        std::array<double, 2> out = roots;
        for (std::size_t i = rows_; i-- > 0;) {
            const auto n = static_cast<std::size_t>((*counts_)[i]);
            const double* row = grad_.data() + i * width_;
            double v = row[0];
            for (std::size_t a = 1; a < n; ++a) v = row[a] > v ? row[a] : v;
            if (eps != 0.) {
                double mean = 0.;
                for (std::size_t a = 0; a < n; ++a) mean += row[a] * q[i * width_ + a];
                v = (1. - eps) * v + eps * mean;
            }
            const Sequence s = (*parents_)[i];
            if (s.info < 0) out[static_cast<std::size_t>((*seats_)[i])] += v;
            else grad_[static_cast<std::size_t>(s.info) * width_ + s.action] += v;
        }
        return out;
    }

    // Saddle-point gap of the magnet-regularized game max_x0 min_x1 u_0 - alpha B(x0; rho0) + alpha B(x1; rho1).
    Regularized regularized(const MmdView& v, double alpha, const MmdConfig& cfg) {
        if (!(alpha > 0.)) throw std::invalid_argument("regularized gap needs alpha > 0");
        Regularized r;
        const double eps = cfg.eps;
        play(v.policy, v.tremble, eps, sigma_.data());
        const auto roots = tr_->sequence_values(sigma_.data(), grad_.data());
        ++traversals_;
        // u_0 at the played profile: sum over seat-0 sequences of g * x plus the empty-sequence term.
        sequences(sigma_.data(), xseq_.data());
        double u0 = roots[0];
        for (std::size_t i = 0; i < rows_; ++i)
            if ((*seats_)[i] == 0)
                for (std::size_t a = 0; a < width_; ++a) u0 += grad_[i * width_ + a] * xseq_[i * width_ + a];
        r.value = u0;
        for (int seat = 0; seat < 2; ++seat) {
            psi_gradient(seat, v.magnet, v.log_magnet, cfg.mirror, eps, v.tremble, v.weights, psi_r_.data());
            const double psi_rho = psi_value(seat, v.magnet, v.log_magnet, cfg.mirror, eps, v.tremble, v.weights);
            play(v.magnet, v.tremble, eps, sigma_scratch());
            sequences(scratch_.data(), yseq_.data());
            double rho_dot = 0.;
            for (std::size_t i = 0; i < rows_; ++i)
                if ((*seats_)[i] == seat)
                    for (std::size_t a = 0; a < width_; ++a) rho_dot += psi_r_[i * width_ + a] * yseq_[i * width_ + a];
            auto divergence = [&](const double* pi, const double* log_pi) {
                const double psi_x = psi_value(seat, pi, log_pi, cfg.mirror, eps, v.tremble, v.weights);
                play(pi, v.tremble, eps, sigma_scratch());
                sequences(scratch_.data(), xseq_.data());
                double dot = 0.;
                for (std::size_t i = 0; i < rows_; ++i)
                    if ((*seats_)[i] == seat)
                        for (std::size_t a = 0; a < width_; ++a) dot += psi_r_[i * width_ + a] * xseq_[i * width_ + a];
                return psi_x - psi_rho - (dot - rho_dot);
            };
            r.divergence[static_cast<std::size_t>(seat)] = divergence(v.policy, v.log_policy);
            // Regularized best response: argmin <-g - alpha grad psi(rho), x> + alpha psi(x).
            for (std::size_t k = 0; k < rows_ * width_; ++k) ell_[k] = -grad_[k] - alpha * psi_r_[k];
            std::copy(v.policy, v.policy + rows_ * width_, star_.begin());
            if (v.log_policy) std::copy(v.log_policy, v.log_policy + rows_ * width_, star_log_.begin());
            const double root = prox(seat, ell_.data(), alpha, cfg.mirror, eps, v.tremble, v.weights, star_.data(),
                                     star_log_.data());
            const double div = divergence(star_.data(), star_log_.data());
            double lin = roots[static_cast<std::size_t>(seat)];
            for (std::size_t i = 0; i < rows_; ++i)
                if ((*seats_)[i] == seat)
                    for (std::size_t a = 0; a < width_; ++a) lin += grad_[i * width_ + a] * xseq_[i * width_ + a];
            r.best[static_cast<std::size_t>(seat)] = lin - alpha * div;
            r.best_dual[static_cast<std::size_t>(seat)] =
                -root + roots[static_cast<std::size_t>(seat)] + alpha * psi_rho - alpha * rho_dot;
        }
        r.gap = r.best[0] + r.best[1] + alpha * (r.divergence[0] + r.divergence[1]);
        return r;
    }

    // One MMD iteration t (1-based).
    void step(const MmdView& v, const MmdConfig& cfg, std::int64_t t) {
        const double eta = cfg.eta_at(t), alpha = cfg.alpha_at(t);
        if (!cfg.alternating) {
            feedback(v, cfg, -1);
            update(v, cfg, 0, eta, alpha);
            update(v, cfg, 1, eta, alpha);
        } else {
            for (int seat = 0; seat < 2; ++seat) {
                feedback(v, cfg, seat);
                update(v, cfg, seat, eta, alpha);
            }
        }
        move_magnet(v, cfg, t);
        if (v.average) {
            play(v.policy, v.tremble, cfg.eps, sigma_.data());
            own_reach(sigma_.data(), own_.data());
            for (std::size_t i = 0; i < rows_; ++i)
                for (std::size_t a = 0; a < width_; ++a) v.average[i * width_ + a] += own_[i] * sigma_[i * width_ + a];
        }
    }

    void advance(const MmdView& v, const MmdConfig& cfg, std::int64_t start, std::int64_t end) {
        if (cfg.eps < 0. || cfg.eps >= 1.) throw std::invalid_argument("eps must be in [0, 1)");
        if (cfg.eps > 0. && !v.tremble) throw std::invalid_argument("eps > 0 needs a tremble reference");
        for (std::int64_t t = start + 1; t <= end; ++t) step(v, cfg, t);
    }

    // CFR-family regret minimization in the perturbed game (local sets Delta_eps): regrets on pi from
    // counterfactual values under the played sigma (chain-rule factor 1 - eps), realization weights of sigma.
    template <int Kind>
    void perturbed_advance(const StrategyView& s, const Schedule<Kind>& schedule, const double* q, double eps,
                           std::int64_t start, std::int64_t end) {
        const auto& game = tr_->game();
        for (std::int64_t t = start + 1; t <= end; ++t)
            for (int seat = 0; seat < 2; ++seat) {
                play(s.current, q, eps, sigma_.data());
                tr_->seat_values(sigma_.data(), seat);
                ++traversals_;
                const auto& qcf = tr_->workspace().q;
                for (std::size_t k = 0; k < rows_ * width_; ++k) q_[0][k] = (1. - eps) * qcf[k];
                own_reach(sigma_.data(), own_.data());
                for (std::size_t i = 0; i < rows_; ++i)
                    for (std::size_t a = 0; a < width_; ++a) star_[i * width_ + a] = own_[i] * sigma_[i * width_ + a];
                apply_seat(s, q_[0].data(), star_.data(), game.counts(), game.seats(), seat, schedule, t, t);
            }
    }

private:
    static double weight(const double* weights, std::size_t i) noexcept { return weights ? weights[i] : 1.; }

    static double derivative(Mirror mirror, double p, double log_p) noexcept {
        return mirror == Mirror::entropy ? log_p + 1. : p;
    }

    double local_value(std::size_t i, const double* pi, const double* log_pi, Mirror mirror) const noexcept {
        const auto n = static_cast<std::size_t>((*counts_)[i]);
        double d = 0.;
        for (std::size_t a = 0; a < n; ++a) {
            const std::size_t k = i * width_ + a;
            d += mirror == Mirror::entropy ? (pi[k] == 0. ? 0. : pi[k] * log_pi[k]) : .5 * pi[k] * pi[k];
        }
        return d;
    }

    double* sigma_scratch() {
        scratch_.resize(rows_ * width_);
        return scratch_.data();
    }
    std::vector<double>& scratch_c() {
        cost_.resize(rows_ * width_);
        return cost_;
    }

    // Feedback of the current iterate: the sequence-form gradient (dilated) or local action values.
    // seat = -1: both seats from the same profile (simultaneous).
    void feedback(const MmdView& v, const MmdConfig& cfg, int seat) {
        play(v.policy, v.tremble, cfg.eps, sigma_.data());
        if (cfg.feedback == Feedback::dilated) {
            tr_->sequence_values(sigma_.data(), grad_.data());
            ++traversals_;
            return;
        }
        for (int s = 0; s < 2; ++s) {
            if (seat >= 0 && s != seat) continue;
            tr_->seat_values(sigma_.data(), s);
            ++traversals_;
            auto& q = q_[static_cast<std::size_t>(s)];
            const auto& qcf = tr_->workspace().q;
            std::copy(qcf.begin(), qcf.end(), q.begin());
            if (cfg.feedback == Feedback::local_conditional) {
                tr_->counterfactual_mass(sigma_.data(), s, mass_.data());
                ++traversals_;
                for (std::size_t i = 0; i < rows_; ++i) {
                    if ((*seats_)[i] != s) continue;
                    for (std::size_t a = 0; a < width_; ++a)
                        q[i * width_ + a] = mass_[i] > 0. ? q[i * width_ + a] / mass_[i] : 0.;
                }
            }
        }
    }

    void update(const MmdView& v, const MmdConfig& cfg, int seat, double eta, double alpha) {
        const double beta = 1. + alpha * eta;
        const double eps = cfg.eps;
        if (cfg.feedback == Feedback::dilated) {
            psi_gradient(seat, v.policy, v.log_policy, cfg.mirror, eps, v.tremble, v.weights, psi_t_.data());
            psi_gradient(seat, v.magnet, v.log_magnet, cfg.mirror, eps, v.tremble, v.weights, psi_r_.data());
            for (std::size_t k = 0; k < rows_ * width_; ++k)
                ell_[k] = -eta * grad_[k] - psi_t_[k] - alpha * eta * psi_r_[k];
            prox(seat, ell_.data(), beta, cfg.mirror, eps, v.tremble, v.weights, v.policy, v.log_policy);
            return;
        }
        const auto& q = q_[static_cast<std::size_t>(seat)];
        for (std::size_t i = 0; i < rows_; ++i) {
            if ((*seats_)[i] != seat) continue;
            const auto n = static_cast<std::size_t>((*counts_)[i]);
            double* p = v.policy + i * width_;
            if (cfg.mirror == Mirror::entropy) {
                double* lp = v.log_policy + i * width_;
                const double* lr = v.log_magnet + i * width_;
                double top = -std::numeric_limits<double>::infinity();
                for (std::size_t a = 0; a < n; ++a) {
                    local_[a] = (lp[a] + alpha * eta * lr[a] + eta * (1. - eps) * q[i * width_ + a]) / beta;
                    top = std::max(top, local_[a]);
                }
                double sum = 0.;
                for (std::size_t a = 0; a < n; ++a) sum += std::exp(local_[a] - top);
                const double lse = top + std::log(sum);
                for (std::size_t a = 0; a < n; ++a) {
                    lp[a] = local_[a] - lse;
                    p[a] = std::exp(lp[a]);
                }
            } else {
                const double* r = v.magnet + i * width_;
                for (std::size_t a = 0; a < n; ++a)
                    local_[a] = (p[a] + alpha * eta * r[a] + eta * (1. - eps) * q[i * width_ + a]) / beta;
                project_simplex(local_.data(), p, n, sorted_.data());
            }
        }
    }

    void move_magnet(const MmdView& v, const MmdConfig& cfg, std::int64_t t) {
        if (cfg.magnet == MagnetRule::fixed) return;
        if (cfg.magnet == MagnetRule::copy) {
            if (t % cfg.magnet_every != 0) return;
            std::copy(v.policy, v.policy + rows_ * width_, v.magnet);
            if (cfg.mirror == Mirror::entropy) std::copy(v.log_policy, v.log_policy + rows_ * width_, v.log_magnet);
            return;
        }
        const double r = cfg.magnet_rate;
        for (std::size_t i = 0; i < rows_; ++i) {
            const auto n = static_cast<std::size_t>((*counts_)[i]);
            double* m = v.magnet + i * width_;
            if (cfg.mirror == Mirror::entropy) {
                double* lm = v.log_magnet + i * width_;
                const double* lp = v.log_policy + i * width_;
                double top = -std::numeric_limits<double>::infinity();
                for (std::size_t a = 0; a < n; ++a) {
                    lm[a] = (1. - r) * lm[a] + r * lp[a];
                    top = std::max(top, lm[a]);
                }
                double sum = 0.;
                for (std::size_t a = 0; a < n; ++a) sum += std::exp(lm[a] - top);
                const double lse = top + std::log(sum);
                for (std::size_t a = 0; a < n; ++a) {
                    lm[a] -= lse;
                    m[a] = std::exp(lm[a]);
                }
            } else {
                const double* p = v.policy + i * width_;
                for (std::size_t a = 0; a < n; ++a) m[a] = (1. - r) * m[a] + r * p[a];
            }
        }
    }

    Traversal* tr_;
    std::size_t rows_ = 0, width_ = 0;
    const std::vector<std::int64_t>* counts_ = nullptr;
    const std::vector<std::int64_t>* seats_ = nullptr;
    const std::vector<Sequence>* parents_ = nullptr;
    std::vector<double> sigma_, grad_, psi_t_, psi_r_, ell_, star_, star_log_, xseq_, yseq_, mass_, own_, sorted_,
        local_, scratch_, cost_;
    std::array<std::vector<double>, 2> q_;
    std::uint64_t traversals_ = 0;
};

}  // namespace negamix
