# Spectral control of moving-magnet MMD

For an interior saddle, let `K` be the derivative of the payoff
differences with respect to gauge-fixed policy logits. With
`c=1/(1+eta*alpha)`, the policy blocks are `P=c(I+eta K)` and
`M=(1-c)I`. The magnet blocks are `gamma P` and
`(1-gamma)I+gamma M`. For each eigenvalue lambda of K, substitute
`a=c(1+eta lambda)` in the two-by-two characteristic polynomial
with trace `a+1-gamma*c` and determinant `(1-gamma)*a`.
The same identity applies when K is defective, although eigenvalues
alone then omit the higher-order factors in powers of the update.

At an interior matrix saddle, K is similar to a skew-symmetric
matrix through the players' positive categorical Fisher geometry.
For a nonzero frequency omega, use dimensionless variables
`eta*omega`, `alpha/omega`, and `gamma`. Raw parameters
transfer under payoff scaling by changing eta inversely and alpha
proportionally. For multiple modes, minimize the maximum root
modulus over the frequencies. For a known interval one can maximize
over its frequencies first. The single-frequency coalescent parameters
are not generally minimax on a wide interval. In particular, a mode
with frequency tending to zero has a root tending to one for fixed
parameters, so a badly conditioned spectrum cannot inherit the
single-mode speed uniformly. A zero mode along an equilibrium
family instead represents a neutral direction and is excluded from
transverse contraction.

| Matrix game | Published sustained 1e-6 | Frequency-scaled tuning | Entropic EG |
| --- | ---: | ---: | ---: |
| Matching pennies | 761–857 | 47–51 | 119–134 |
| RPS | 2,632–2,681 | 57–60 | 130–134 |
| Perturbed RPS | 25,049–26,081 | 70–73 | 122–136 |

Ranges use three declared non-equilibrium starts. Frequency-scaled
tuning holds eta*omega=20 and uses the finite coalescing-root family.
It is more conservative than the eta=1,000 perturbed-only experiment.
Transferring the raw perturbed-RPS parameters to pennies or ordinary
RPS failed the gate. EG uses eta*omega=.5 and two payoff passes.
The archive includes full spectra, measured tail factors, total run
wall times and traversal counts. The earlier 8-million-iteration
alternating CFR+ reference and weighted-average results remain
available under the [convergence ladder](convergence-ladder.md).
The stored run times measure the benchmark horizon, rather than the
time to the first sustained hit.

## Kuhn boundary and equilibrium family

On four interior points of the Kuhn equilibrium family, the
support-restricted conditional payoff derivative has one neutral
equilibrium-family direction. We explicitly verified that it
annihilates the analytical tangent. The binary log odds already
remove the softmax gauge. No tested decision row has zero
counterfactual reach at those four points.

For an inactive action with fixed strict disadvantage Delta,
the log-policy/log-magnet linear system has a common drift. Its
leading log-odds decay per update is
`-gamma*eta*Delta/(gamma+eta*alpha)`. This is separate from the
active-support spectral roots. At a weakly inactive action the
strict-gap calculation ceases to predict exponential decay.

The Kuhn minimax diagnostic includes all nonneutral active
modes across the four family points and the slowest inactive
decay factor. Its bounded parameter search selected
eta=148.412556, alpha=.52578725, gamma=.49420628.
The published operator needed 3,656–4,119 updates to the sustained
gate across uniform and three random starts. Frequency-scaled
transfer needed 101–111 and Kuhn minimax needed 80–88.
Raw matrix transfer failed. The spectra and finite-difference
cross-checks, inactive gaps, update-power norms, parameters and
trajectories are archived. All rates are local and the multiple
starts are empirical checks.

No novelty claim is made. Relevant comparisons include MMD's
original moving-magnet method, mirror-prox, and optimistic
updates in bilinear games.
[Sokota et al.](https://arxiv.org/abs/2206.05825) ·
[Nemirovski, mirror-prox](https://doi.org/10.1137/S1052623403425629) ·
[Daskalakis et al., optimistic dynamics](https://arxiv.org/abs/1711.00141)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python training/spectral_control.py "$OUT"
```

[Results and exact spectra](../results/spectral-control/summary.json)
