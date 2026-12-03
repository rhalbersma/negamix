# SPDX-License-Identifier: BSL-1.0
"""Track 3: information quantities versus certificate deterioration (docs/c5-information-allocation.md). Exact.

Region with a FIXED continuation: the rival's typed best-response value B(w) = max_c <w, v_c> (sublinear) of
the unnormalized entry weights w = m * b (mass m, posterior b over N private states), payoffs |v| <= U.
(1) Weight change bound: |B(w') - B(w)| <= U (|m' - m| + m' ||b' - b||_1) <= U (|dm| + m' sqrt(2 KL(b'||b))).
(2) Reveal (information) bound: if a reveal o ~ p splits the public state, the rival's value of information
    VOI = sum_o B(m p_o b_o) - B(m b) satisfies 0 <= VOI <= (span/2) m sum_o p_o ||b_o - b||_1 <= U m sqrt(2 I),
    I = I(X; O | public) = expected KL (suspense). A frontier that hides o from the rival is certified by adding it.
Examples: E1 large I, zero VOI; E2 small I, VOI ~ sqrt(I) (and knife-edge margins); E3 rare reveal, large span;
E4 chance branching: certificate-driven allocation vs uniform deepening.
"""
import numpy as np

def B(w, V): return float((V @ w).max())          # V: plans x states

def kl(p, q): m = p > 0; return float((p[m] * np.log(p[m] / q[m])).sum())

def main():
    rng = np.random.default_rng(0); worst1 = worst2 = 0.; tight = []
    for _ in range(3000):
        N, C, K = rng.integers(2, 6), rng.integers(2, 5), rng.integers(2, 5)
        V = rng.uniform(-1, 1, (C, N)); U = np.abs(V).max(); span = V.max() - V.min()
        m, m2 = rng.uniform(0, 1, 2); b, b2 = rng.dirichlet(np.ones(N)), rng.dirichlet(np.ones(N))
        lhs = abs(B(m2 * b2, V) - B(m * b, V)); rhs = U * (abs(m2 - m) + m2 * np.sqrt(2 * kl(b2, b)))
        worst1 = max(worst1, lhs - rhs)
        joint = rng.dirichlet(np.ones(N * K)).reshape(N, K)      # p(X, o)
        bX = joint.sum(1); po = joint.sum(0); bo = joint / po      # posteriors b_o = p(X|o)
        voi = sum(B(m * po[o] * bo[:, o], V) for o in range(K)) - B(m * bX, V)
        I = sum(po[o] * kl(bo[:, o], bX) for o in range(K))
        mid = .5 * span * m * sum(po[o] * np.abs(bo[:, o] - bX).sum() for o in range(K))
        worst2 = max(worst2, voi - mid, mid - U * m * np.sqrt(2 * I), -voi)
        if voi > 1e-9: tight.append(voi / (U * m * np.sqrt(2 * I)))
    print(f'(1) weight-change bound: max violation {worst1:.1e} (<= 0)')
    print(f'(2) reveal bound 0 <= VOI <= (span/2) m E||b_o-b|| <= U m sqrt(2I): max violation {worst2:.1e};'
          f' tightness VOI / U m sqrt(2I): median {np.median(tight):.3f}, max {max(tight):.3f}')
    # E1: large information, zero strategic value (state-independent continuation values)
    N = 8; V = np.tile(rng.uniform(-1, 1, (3, 1)), (1, N)); po = np.full(N, 1 / N); bo = np.eye(N)
    voi = sum(B(po[o] * bo[:, o], V) for o in range(N)) - B(np.full(N, 1 / N), V)
    print(f'E1: full reveal of 8 equiprobable states (I = {np.log(N):.2f} nats), state-independent values: VOI = {voi:.1e}')
    # E2: small information, VOI ~ sqrt(I): two states, two actions favouring each state, reveal with tiny tilt
    V = np.array([[1., -1.], [-1., 1.]]); out = []
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        joint = np.array([[.25 + eps, .25 - eps], [.25 - eps, .25 + eps]]); bX = joint.sum(1); po = joint.sum(0); bo = joint / po
        voi = sum(B(po[o] * bo[:, o], V) for o in range(2)) - B(bX, V); I = sum(po[o] * kl(bo[:, o], bX) for o in range(2))
        out.append(f'I={I:.1e}: VOI={voi:.1e} (VOI/I={voi / I:.0f})')
    print('E2: knife-edge prior (rival indifferent), tiny reveal: ' + '; '.join(out))
    # E3: rare reveal with large span: reveal prob 0.01 exposes a state whose continuation swing is 100
    V = np.array([[0., 0.], [-100., 100.]]); joint = np.array([[.5, 0.], [.49, .01]]); bX = joint.sum(1); po = joint.sum(0); bo = joint / po
    voi = sum(B(po[o] * bo[:, o], V) for o in range(2)) - B(bX, V); I = sum(po[o] * kl(bo[:, o], bX) for o in range(2))
    print(f'E3: rare reveal (prob {po[1]:.2f}), span 200: I = {I:.3f} nats, VOI = {voi:.2f} (bound {np.abs(V).max() * np.sqrt(2 * I):.2f})')
    # E4: chance node with 64 outcomes; per-outcome certificate gap g_i (heavy tailed), sensitivity s_i in {0,1}, cost c_i
    g = rng.pareto(1.5, 64) * .01; s = (rng.uniform(size=64) < .4).astype(float); c = rng.integers(1, 20, 64).astype(float)
    target = .05 * (s * g).sum()
    order = np.argsort(-(s * g) / c); spent = 0.; rem = (s * g).sum(); k = 0
    while rem > target: i = order[k]; rem -= s[i] * g[i]; spent += c[i]; k += 1
    print(f'E4: 64 chance outcomes, certify residual <= 5% of initial: priority sensitivity*gap/cost expands {k} outcomes'
          f' at cost {spent:.0f}; uniform deepening of all outcomes costs {c.sum():.0f}')

if __name__ == '__main__':
    main()
