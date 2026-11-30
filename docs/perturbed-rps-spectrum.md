# Perturbed RPS moving-magnet stability

The original example normalizes the matrix
`[[0,-3,3],[3,0,-1],[-3,1,0]]` by shifting by 3 and dividing by 6.
The skew part has null vector `(1,3,3)`. The unique interior Nash
strategy on both seats is **(1/7, 3/7, 3/7)**, with row value **1/2**
in the normalized game. Exact exploitability is NashConv divided by
two. The matrix and regularized fixed-point comparison use the authors'
source at revision `0505c94ed30eaee5d239cdb7e07642dc63facefa`.
[Paper](https://arxiv.org/abs/2206.05825) ·
[Original matrix definition](https://github.com/ssokota/mmd/blob/0505c94ed30eaee5d239cdb7e07642dc63facefa/examples/nfg/perturbed_rps.py)

## Full reduced Jacobian

For each of the two policies and two magnets use coordinates
`u = (log(p1/p3), log(p2/p3))`. Lift with `B = [I; 0]` and reduce
with `C = [I | -1]`. This gives eight coordinates and removes all
four additive softmax gauges. At Nash let
`D = (diag(p) - ppᵀ) B`. The payoff coupling in both directions is

```text
H = C A D = C (-Aᵀ) D = (1/14) [[1,-4],[2,-1]].
```

Its eigenvalues are ±i/√28. The constant shift in the normalized
payoffs vanishes under C. Let `c = 1/(1+ηα)`,
`P = c [[I, ηH], [ηH, I]]` and `M = (1-c) I₄`.
For the paper's geometric magnet update toward the **new** policy,
the complete linearization in policy-then-magnet order is

```text
J = [[P, M], [γP, (1-γ) I₄ + γM]].
```

For η=.1, α=1, γ=.05 the eigenvalue pairs are
**0.864140296 ± 0.010897852i** and
**0.999496067 ± 0.006282351i**, each with multiplicity two.
The spectral radius is **0.9995158111166**, an e-folding time of
approximately 2,065 updates. Centered differences at step 1e-5
agree with the analytic entries within 1.13e-11. An independent
probability-space implementation verifies the exact update, including
which policy is used in the magnet. The NFG class in the upstream
repository uses its old policy for the magnet, while the paper's
Appendix H.5 and the upstream EFG implementation use the new one.
Both orderings were benchmarked. This Jacobian is for H.5.
[Appendix H.5](https://arxiv.org/pdf/2206.05825) ·
[NFG source](https://github.com/ssokota/mmd/blob/0505c94ed30eaee5d239cdb7e07642dc63facefa/mmd/nfg/learners.py) ·
[EFG source](https://github.com/ssokota/mmd/blob/0505c94ed30eaee5d239cdb7e07642dc63facefa/mmd/efg/learners.py)

## Spectral optimization

For either signed imaginary mode set `s = c η/√28` and `r=1-γ`.
For the positive mode the two roots have trace `1+rc+i s` and
determinant `r(c+i s)`. In particular
`Re[(1-λ₁)(1-λ₂)] = 0`. If both roots had modulus less than
1/√2, the arguments of each `1-λ` would have magnitude less than
π/4. Their product would have positive real part. Hence **1/√2**
is a lower bound, independent of a finite parameter grid.

A coalescing-root family attains the bound in the limit. Set
`d=η/√28`, `c=2/(1+d+sqrt(1+d²))`,
`α=(1/c-1)/η`, and `γ=1-1/(2-c)`.
As η grows, c tends to zero and the roots approach (1+i)/2
and its conjugate. The equal-root limit is an infimum. A finite
positive η and α cannot attain equality, since it would require
zero real determinant and a positive imaginary determinant.
The complete 3-D scan covers η from .025 to 1,000, α from .025 to
2, and γ from .025 to .975. The spectral family supplies precise
parameters between grid points.

| η | α | γ | Predicted radius | Observed raw tail factor, three starts | Updates to sustained 1e-6 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| .1 | 1 | .05 | .999515811 | .99951673–.99951681 | 25,070–26,165 |
| 10 | .151395615 | .375866215 | .728572860 | .74077–.74094 | 59–61 |
| 100 | .184114432 | .486780491 | .707353886 | .72054–.72061 | 53–55 |
| 1,000 | .188483559 | .498677134 | .707109260 | .72047–.72050 | 52–55 |

The rates fit the log error in reduced logits between 1e-4 and
1e-10. The coalescing roots introduce a polynomial factor
`t ρ^t` for generic perturbations. Removing `log(t+1)` from
the fitted log-distance for η=1,000 gives .70998–.71053 across
the three far starts and .70801 from the small perturbation.
A literal update-by-update ratio is sensitive to rotation and
initial transients.

The 10,000-update failure was **slow contraction**, not a numerical
floor. The 60,000-update repeat with published parameters stayed
below 1e-6 on the last 1,000 updates in all three starts, reaching
approximately 1e-13. That later floor is consistent with float64
roundoff. The analytic and numerical Jacobians agree and the
non-equilibrium runs enter the predicted tail. These three starts
do not prove global convergence. η=1,000 gives the smallest
tested radius, while η=100 is nearly as fast on these starts.

```sh
python training/perturbed_rps_spectrum.py "$OUT/spectrum"
python training/plot_perturbed_spectrum.py results/convergence-ladder/spectrum "$OUT/spectrum.svg"
```

[Heatmaps and convergence plot](../results/convergence-ladder/spectrum/diagnostics.svg)
· [Eigenvalues and linearization checks](../results/convergence-ladder/spectrum/summary.json)
