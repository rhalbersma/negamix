# Standard Leduc with globally shared spectral parameters

This exact rank-isomorphic enumerator follows the two-player OpenSpiel
rules: one-chip ante, two- and four-chip raise increments, at most
two raises per round, and seat 0 opening both rounds. It enumerates the
rank chance weights induced by the six physical cards. The sequence-form
LP value is -0.085606424078 native chips. Its exact BR gap vanishes
within 1e-8 chips. An independent test checks the root critic against
the sequence-form payoff and tests the tremble feasibility constraints.
This is a source-audited independent implementation. An OpenSpiel
binary cross-check was unavailable in the workspace.
[OpenSpiel rules at the audited source revision](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/games/leduc_poker/leduc_poker.cc)

## Strategically active spectrum

An arbitrary LP behavioral completion gave a local indifference
residual of 22 chips because continuation on zero-own-reach rows was
arbitrary. We excluded that completion from inference and solved a
sequence LP with the realization constraints x_ha >= epsilon x_h.
With epsilon=1e-4 the active chart contains 113 gauge-fixed log ratios,
one near-zero mode, and active indifference residual 4.75e-12 chips.
Inactive probabilities are held at their trembled values while the
active probabilities renormalize within their remaining mass.
Central differences differentiate the whole conditional critic, so
opponent reach, public-card posteriors and continuations can all move.
A separate directional finite difference agreed to 6.95e-11.

Nonzero imaginary frequencies are **0.0189936–3.00802** per native chip
unit, with maximum absolute real part about 9e-11. The frequency ratio
is **158.37**. At epsilon=.001 the support changes and the ratio drops
to about **61**. This is meaningful as an active-face frequency ratio,
with sensitivity to the selected trembling game. It is not a bound
over arbitrary off-path or inactive-action perturbations.

Let omega_max be the fastest active frequency. Dimensionless parameters
are (eta*omega_max, alpha/omega_max, gamma). The minimax solver optimizes
over all nonzero eigenvalues on this face with one shared triple.
To measure its local asymptotic factor we perturb the equilibrium
in the leading real conjugate subspace, measure amplitude against a
left eigenvector, and compare the nonlinear trajectory against powers
of the full coupled Jacobian. This measurement holds the inactive
tremble fixed.

| Method | eta*omega_max | alpha/omega_max | gamma | Predicted factor | Measured modal factor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published | .300802 | .332444 | .050000 | .999995123 | .999995124 |
| Raw Kuhn transfer | 446.428 | .174795 | .494206 | 5.626875 | 5.626869 |
| Frequency-scaled Kuhn | 84.7756 | .920470 | .494206 | .999994132 | .999994130 |
| Leduc face minimax | .681814 | .342426 | .103895 | .999990386 | .999990387 |

Eigenspectrum estimation plus numerical minimax selection took about
.23 seconds on one CPU thread, excluding the LP and compilation.
The static runs count two seat update traversals per iteration.
Cold-start 10,000-update runs across uniform and two random starts
ended at **18.26–217.60 mbb/hand** for the published operator,
**843.59–1,318.15** for frequency-scaled Kuhn, and
**2.89–465.28** for face minimax. None attained the gate.
Tail log fits are archived as descriptive values. The oscillatory
cold-start traces provide no defensible common asymptotic rate.
The local measured modal factors above apply only to the controlled
face perturbation.

A non-oracular online controller estimated four fast eigenvalues of the
current conditional Q derivative by matrix-free Arnoldi every 250
steps. It restricted the largest per-row policy TV to .1 and used
shared rates throughout. It did not use exploitability to accept
updates. It ended at **10.34–384.05 mbb/hand** and spent **.55–.57 s**
on spectral estimation per start, using about **11,800** total full
critic traversals for 10,000 strategic updates. A fast-mode-only
controller does not estimate or protect the entire slow spectrum.
Alternating CFR+ reached **0.184 micro-BB/hand** on its realization
average at 100,000 iterations from uniform. Its final current policy
scored **336.01 micro-BB/hand**.

## What conditioning explains

Perturbed RPS has a single nonzero rotation frequency. The four Kuhn
equilibrium faces have frequencies .42756–.57122 per ante, ratio 1.336.
Active modes alone increase the global Kuhn minimax factor to **.86206**.
Accounting for the inactive-action decay constraint takes it to
**.88981**, versus the single-frequency RPS infimum **.70711**.
This accounts for part of the smaller acceleration. The denominator
also changes: published MMD needed about 25–26k updates in perturbed RPS
and only 3.7–4.1k in Kuhn. The tuned Kuhn and perturbed runs have
different nonlinear transients and boundary behavior. The 480x versus
46x contrast cannot be attributed solely to a condition number.
Leduc's much wider active frequency span empirically limits one global
triple. This work adds no information-set-specific preconditioning.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python training/standard_leduc_spectral.py "$OUT/static" --steps 10000
python training/standard_leduc_spectral.py "$OUT/local" --spectrum-only
python training/standard_leduc_spectral.py "$OUT/sensitivity" --tremble .001 --spectrum-only
python training/standard_leduc_spectral.py "$OUT/adaptive" --adaptive-only --steps 10000
python training/standard_leduc_spectral.py "$OUT/cfr" --cfr-only --steps 100000
```

[Exact curves, costs and spectra](../results/standard-leduc-spectral/)
