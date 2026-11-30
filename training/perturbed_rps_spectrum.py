"""Reduced-gauge moving-magnet stability audit. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from matrix_ladder import GAMES


A = GAMES['perturbed']
NASH = np.array([1., 3., 3.]) / 7
EQUILIBRIUM = np.tile(np.log(NASH[:-1] / NASH[-1]), 4)
REDUCE = np.column_stack((np.eye(2), -np.ones(2)))
OMEGA = 1 / np.sqrt(28)


def probabilities(state):
    return np.exp(log_softmax(np.column_stack((state.reshape(4, 2), np.zeros(4))), axis=1))


def update(state, eta, alpha, gamma):
    old = np.column_stack((state.reshape(4, 2), np.zeros(4)))
    x, y, _, _ = probabilities(state)
    policy = (old[:2] + eta * (np.stack((A @ y, -A.T @ x)) + alpha * old[2:])) / (1 + eta * alpha)
    magnet = (1 - gamma) * old[2:] + gamma * policy
    result = np.vstack((policy, magnet))
    return (result[:, :-1] - result[:, -1:]).ravel()


def jacobian(eta, alpha, gamma):
    softmax_tangent = (np.diag(NASH) - np.outer(NASH, NASH))[:, :2]
    c = 1 / (1 + eta * alpha)
    own = np.eye(2)
    p = c * np.block([[own, eta * REDUCE @ A @ softmax_tangent],
                      [-eta * REDUCE @ A.T @ softmax_tangent, own]])
    m = (1 - c) * np.eye(4)
    return np.block([[p, m], [gamma * p, (1 - gamma) * np.eye(4) + gamma * m]])


def spectrum(eta, alpha, gamma):
    c = 1 / (1 + eta * alpha)
    s = eta * c * OMEGA
    r = 1 - gamma
    return np.roots([1, -(1 + r * c + 1j * s), r * (c + 1j * s)])


def tuned(eta):
    d = eta * OMEGA
    c = 2 / (1 + d + np.sqrt(1 + d * d))
    return eta, (1 / c - 1) / eta, 1 - 1 / (2 - c)


def exploit(state):
    x, y, _, _ = probabilities(state)
    conv = max(0., (A @ y).max() + (-A.T @ x).max())
    return conv / 2


def rate(norms, times):
    use = (norms < 1e-4) & (norms > 1e-10)
    if use.sum() < 3:
        return None
    slope, _ = np.polyfit(times[use], np.log(norms[use]), 1)
    return float(np.exp(slope))


def validate(params):
    J = jacobian(*params)
    direct = np.linalg.eigvals(J)
    reduced = spectrum(*params)
    assert np.allclose(max(abs(direct)), max(abs(reduced)), atol=1e-7)
    assert np.allclose(update(EQUILIBRIUM, *params), EQUILIBRIUM, atol=1e-13)
    delta = np.random.default_rng(161).normal(size=8)
    delta /= np.linalg.norm(delta)
    derivative = []
    for epsilon in (1e-3, 1e-4, 1e-5, 1e-6):
        diffs = np.eye(8) * epsilon
        numerical = np.column_stack([(update(EQUILIBRIUM + d, *params)
                                      - update(EQUILIBRIUM - d, *params)) / (2 * epsilon) for d in diffs])
        remainder = (update(EQUILIBRIUM + epsilon * delta, *params) -
                     EQUILIBRIUM - epsilon * J @ delta)
        derivative.append([epsilon, float(np.max(abs(numerical - J))), float(np.linalg.norm(remainder))])
    return dict(jacobian=J.tolist(), eigenvalues=[[float(z.real), float(z.imag)] for z in direct],
                radius=float(max(abs(reduced))), finite_difference=derivative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    choices = {'published': (.1, 1., .05), 'eta10': tuned(10), 'eta100': tuned(100),
               'eta1000': tuned(1000)}
    results = {}
    with (args.output / 'radius-map.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['eta', 'alpha', 'gamma', 'spectral_radius'])
        for eta in np.unique(np.r_[np.geomspace(.025, 1000, 33), .1, 10, 100]):
            for alpha in np.unique(np.r_[np.geomspace(.025, 2, 24), 1.]):
                for gamma in np.unique(np.r_[np.linspace(.025, .975, 25), .05, .5]):
                    writer.writerow([eta, alpha, gamma, max(abs(spectrum(eta, alpha, gamma)))])
    with (args.output / 'trajectories.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['parameters', 'initialization', 'update', 'exploitability', 'nashconv',
                         'logit_distance_to_nash', 'linear_distance_to_nash'])
        for name, params in choices.items():
            test = validate(params)
            J = np.asarray(test['jacobian'])
            test['parameters'] = params
            test['runs'] = {}
            for seed in (42, 7, 123, 161):
                rng = np.random.default_rng(seed)
                if seed == 161:
                    state = EQUILIBRIUM + rng.normal(0, 1e-3, 8)
                else:
                    xy = (np.array([[.64, .25, .11], [.18, .63, .19]]) if seed == 42
                          else rng.dirichlet([4., 2., 1.], size=2))
                    p = np.vstack((xy, np.ones((2, 3))/3))
                    state = np.log(p[:, :-1]/p[:, -1:]).ravel()
                initial = state.tolist()
                linear = state - EQUILIBRIUM
                horizon = 60000 if name == 'published' else 500
                norm = np.zeros(horizon+1)
                values = np.zeros(horizon+1)
                for t in range(horizon+1):
                    norm[t] = np.linalg.norm(state-EQUILIBRIUM)
                    values[t] = exploit(state)
                    if t % (100 if name == 'published' else 1) == 0:
                        writer.writerow([name, seed, t, values[t], 2*values[t],
                                         norm[t], np.linalg.norm(linear)])
                    state = update(state, *params)
                    linear = J @ linear
                remaining_failures = np.flatnonzero(values > 1e-6)
                earliest = int(remaining_failures[-1] + 1) if len(remaining_failures) else 0
                test['runs'][str(seed)] = dict(initial_logits=initial, final=float(values[-1]),
                                              first_stable_below_micro=earliest,
                                              trailing_max=float(values[-100:].max()),
                                              observed_rate=rate(norm, np.arange(len(norm))),
                                              peak=float(values.max()))
            results[name] = test
    (args.output / 'summary.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
