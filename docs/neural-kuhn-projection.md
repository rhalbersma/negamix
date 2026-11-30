# Neural Kuhn as perturbed moving-magnet dynamics

The matrix-game milestone is preserved in [PR 8](https://github.com/rhalbersma/negamix/pull/8).
This follow-on compares neural Kuhn fits of the same exact tabular
operator. Every iteration logs exploitability before the update, on
the target and after fitting. It records binary log-odds error, mean
and maximum binary TV, both KL directions, optimizer evaluation
counts, and diagnostics for the active-face slow modes. The magnet
moves geometrically toward the exact improvement target before
neural projection. All listed scores are native ante units, with
one ante as the BB-equivalent normalization for Kuhn.

## Perturbation model

On the active equilibrium face let J be the full policy-and-magnet
Jacobian. Quotient out the analytical Nash-family tangent using an
orthogonal basis Q. With Jq = Q' J Q, and target-logit fitting error
e_t, the transverse recurrence is

```text
d_(t+1) = Jq d_t + Q' (e_t, 0) + O(||d_t||²)
d_t = Jq^t d_0 + sum_(i<t) Jq^(t-1-i) Q' (e_i, 0) + higher-order terms
```

The magnet component of the immediate error is zero because it
tracks the exact target. Inactive actions have separate boundary
probability dynamics and are excluded from this linear chart.
The convolution uses matrix powers. It is valid for a nonnormal or
defective linearization and gives the finite-horizon amplification
bound using the sum of the respective power norms. A Jordan block
can contribute factors k*rho^(k-1) even with rho below one. At the
.1-bluff equilibrium reference the tuned active radius is .85490
versus .99700 published. The peak power norm over 0–64 updates is
3.32 tuned and 1.32 published. This gives the tuned method a shorter
memory and larger possible short-term amplification.

A 64-step nonlinear perturbation replay validates the recurrence.
For forcing scales 1e-5, 1e-6 and 1e-7, tuned maximum remainder is
1.41e-9, 1.41e-11 and 1.42e-13. The quadratic scaling confirms the
first-order model locally. To measure slow-mode excitation we project
the input impulse onto the invariant subspace of the left Schur
vectors for eigenvalues at least .995 times the transverse radius.
These are observables for slow modes, not an orthogonal decomposition
of the nonnormal dynamics.

In the near-face forward-KL replay, the median squared slow-observable
fraction was **.1333**, against **.1001** for isotropic policy input,
over 468 qualifying steps. For the logit fit it was **.0782** versus
**.1002** across 368 steps. Peak predicted impulse norms had medians
3.01e-5 and 1.94e-7 respectively. This shows mild excess slow
excitation for the tested KL fit and no evidence that slow modes
dominate all projection errors. The reference points are matched to
the eventual equilibrium-family members for these diagnostic replays.
The near-face filter uses active logit distance <.5 and inactive
probability deviation <.01.

## Fit controls

| Arm | Final exploitability | Last-100 max | Sustained 1e-6 |
| --- | ---: | ---: | ---: |
| Published MMD, float32 Adam | .002903 | .004144 | No |
| Tuned MMD, float32 Adam | .072515 | .389534 | No |
| Tuned MMD, float64 Adam | .272427 | .272427 | No |
| Tuned, float64 annealed Adam | .119922 | .263753 | No |
| Tuned, float64 joint loss Adam | .212652 | .316314 | No |
| Tuned, full-network L-BFGS forward KL | 6.02e-7 | 2.69e-6 | No |
| Tuned, frozen-trunk residual L-BFGS forward KL | 2.49e-6 | 5.45e-5 | No |
| Tuned, direct objective / reverse-KL L-BFGS | 4.43e-7 | 1.95e-6 | No |
| Tuned, full-network L-BFGS logit fit, seed 42 | 1.35e-7 | 3.71e-6 | No |
| Tuned, float64 exact residual, all three seeds | ≤1.12e-16 | ≤1.12e-16 | Update 84 |
| Tuned, all four heads plus exact residual correction, three seeds | ≤1.12e-16 | ≤1.12e-16 | Update 84 |

Direct neural MMD uses reverse KL to the analytically normalized
target, which is exactly the direct regularized MMD objective up to a
positive scale and an additive constant. Forward fitting uses
target-to-network KL. The tested L-BFGS runs use progressively
tightened tolerances, and the curve records whether the specified
forward-KL tolerance actually held. KL can be tiny with a very large
logit discrepancy on an almost impossible action. All gradient-only
variants missed the sustained gate, including the two additional
float64 logit-fit seeds. Strategic contraction alone did not lower
the Adam floor under these budgets.

Exact residual correction writes the target log odds into the
independent twelve-entry shortcut, or corrects the difference after
the joint Adam update. This is a deliberately exact representation
control on Kuhn. It preserves tabular contraction and leaves the
auxiliary heads trainable, but it does not demonstrate scalable
neural generalization. No neural Leduc or capped-NNUE architecture
change was made. The standard tabular benchmark is
[reported separately](standard-leduc-spectral.md).

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s training -p test_spectral_control.py
python training/neural_kuhn_spectral.py "$OUT/adam" --steps 1600
python training/neural_kuhn_spectral.py "$OUT/lbfgs" --tuned --double --solver lbfgs --tighten --inner 15 --steps 500
python training/neural_kuhn_spectral.py "$OUT/joint-correct" --tuned --double --joint --correct --inner 8 --steps 400
```

[Full per-update traces and configurations](../results/kuhn-projection/)
