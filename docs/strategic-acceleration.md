# Strategic acceleration in exact tabular games

This experiment starts from [PR #9](https://github.com/rhalbersma/negamix/pull/9) at
`749c064`. It uses the same exact simultaneous conditional-critic
moving-magnet MMD, the same standard Leduc rules, and the same
seat-averaged best-response metric. No neural Leduc, decision-time search,
or NNUE changes are involved. The Kuhn ante is the unit used for the gate.
Standard Leduc has two chips per BB. Matrix-game scores use the
game's payoff units.

## Measurement

The gate requires **100 consecutive exact evaluations at or below
$10^{-6}$**. The recorded final sustained start must still hold at the
end of the run. Gate time includes confirmation and is measured when the
100-point streak completes. Each configuration runs from the same starts
as alternating CFR+ and receives the same wall-clock budget per game.
CFR+ reports current and linearly weighted realization-average policies.
Anderson is compared on current policy. Loops check the wall clock after
each exact evaluation and may overrun by one iteration. JIT warmup is
outside timed regions. Initial exact oracle costs are reported separately.
Periodic online estimates and all in-loop scoring are inside the budget.

The archive records standalone conditional critics, verified candidate
critics (a subset), estimation critics, CFR+ seat updates, and best-response
work in separate fields. One conditional critic evaluates both seats.
An exact Leduc score uses two sequence-form BR passes. A Kuhn score uses
five tree evaluations to compute its two BRs. The SVD, history handling
and extrapolation time are in `aa_seconds`. Rejected and accepted
verification calls both count. An accepted candidate's verified map is
reused on the following step. Curves sample the first eight updates,
every hundredth thereafter, and the terminal evaluation. Gate summaries
use the exact score every step.

## Phase A · Anderson in log-ratio coordinates

One action per information set anchors the gauge for both policy and
magnet. For complete logit state $x=(u,m)$ and base map $F$, take
$r_i=F(x_i)-x_i$. Type-II Anderson solves
$\min_b \lVert r_t-\Delta Rb\rVert_2^2+\lambda^2\lVert b\rVert_2^2$
using a truncated SVD of residual differences, then proposes
$F(x_t)-\Delta F b$. The matrix differences contain both the policy and
magnet coordinates. A cap of $10^3$ on the coefficient one-norm and
50 on the coordinate displacement from $F(x_t)$ apply throughout.
The verification critic checks a candidate's residual against 1.05
times the current residual. Rejection falls back to $F(x_t)$.

The sweep uses depths 2, 4, 8, 16 and 32 for each of the published and
game-tuned maps, with restart on rejection, no restart, half damping,
ridge at $10^{-3}\sigma_{\max}$, and separate exact-exploitability
verification. Merit verification limits candidate exploitability to
1.05 times current or $10^{-7}$, whichever is larger. The additional
weighted safeguard uses the same complete state, but scales residual
coordinates by $\sqrt{p_a p_b}$ with a $10^{-4}$ floor in the
corresponding policy or magnet and uses the same merit test.

At a poker boundary, $x$ does not converge to finite logits if an
action has a strict gap $g>0$. For fixed gap and the geometric magnet
using the new policy, the policy and magnet inactive log-odds decay at
the common slope $-\gamma\eta g/(\gamma+\eta\alpha)$ once their
difference equilibrates. Thus the raw fixed-point residual can stay
positive when probabilities and exact exploitability have converged.
Constant drift also survives the affine Anderson combination.
The archive records the raw residual and max inactive policy and
magnet probabilities throughout. For example, tuned Kuhn finished
below $10^{-15}$ exploitability with both inactive masses below
floating-point resolution and a raw residual of about 5.94.
Off-face, gaps and reach can move
and the constant-gap prediction is only local.

### Phase A results

| Game | Wall budget per start | Tuned base gate start | Example tuned Anderson gate start | All-start passes among published / tuned Anderson settings |
| --- | ---: | ---: | ---: | ---: |
| RPS | 0.30 s | 47–49 | 13–16, depth 8 without restart | 12/25 and 25/25 |
| Perturbed RPS | 0.30 s | 58–64 | 15–16, depth 8 without restart | 2/25 and 25/25 |
| Kuhn | 0.35 s | 81–91 | 72–79, depth 4 with exploitability verification | 0/25 and 8/25 |
| Standard Leduc | 0.75 s | Missed | Missed, all depths and safeguards | 0/25 and 0/25 |

The 100-evaluation confirmed gate in RPS took 5.5–6.7 ms for tuned
MMD and 8.0–8.1 ms for tuned depth 8 without restart. In perturbed
RPS, published depth 16 with ridge gave a large gain over the
published map. It confirmed both starts in 12–15 ms while the
published map itself missed the gate within 300 ms. Tuned MMD is
already fast in this game, and millisecond wall results varied
between short trials. On Kuhn the tuned base confirmed in 8.5–9.0
ms versus 12.7–14.2 ms for tuned depth 4 with merit verification.
That Kuhn Anderson arm made 33–38 verification critic calls
per run and spent 83 ms of its 350 ms budget on extrapolation.

On Leduc at 750 ms, tuned depth 2 with damping reached transient
bests of 17.0–18.7 mbb/hand across the three starts. It made
3,330–3,477 verification critic calls per run and spent approximately
219 ms on extrapolation. The unaccelerated tuned map's transient
bests were 3.73–5.22 mbb/hand. The CFR+ realization average ended
at 0.832–2.223 micro-BB/hand within the same budget. A value near
the threshold still needs the full sustained check. The initial
Kuhn CFR+ uniform result included a late JIT compilation and is
retained in the sweep archive. Use the warmup recheck or
the Phase B baseline for the timed Kuhn comparison.

The extended **2.5-second Leduc** comparison added probability-weighted
depths 4 and 16 for both MMD operators. The best weighted transient was
3.07 mbb/hand, compared with 1.72 mbb/hand for unaccelerated tuned MMD.
None of these policies sustained the gate. The weighted arms made
5,221–7,877 verification critic calls per run and spent .75–1.32 s
on extrapolation. With the same budget, alternating CFR+ sustained
the gate on its realization average from all three starts. Gate
starts were 15,984–32,910 updates and confirmation took .67–1.53 s.
Its final averages were **0.158–0.445 micro-BB/hand**. The current
CFR+ policies missed the gate.

## Phase B · Active-face spectral whitening

Let $K=D_u q$ for gauge-fixed conditional action-value differences
on the active face. For a semisimple nonzero imaginary pair
$Kv=i\omega v$, set $Wv=v/|\omega|$, by conjugacy also on
$\bar v$. This is the spectral function $(-K^2)^{-1/2}$ on
the nonneutral spectral subspace. On the Nash-family tangent use
$Wv=v/\omega_{\max}$ to keep the map finite without applying an
inverse of zero. In computation the zero classification is
$|\lambda|\le10^{-7}$. Then $WK$ has frequencies one in the
ideal case, and the coupled MMD Jacobian uses $WK$ in place of
$K$. This calculation assumes the tested nonzero modes admit an
eigenbasis. It reports its conditioning, finite-difference validation
and norms of powers of the transverse Jacobian in the chosen gauge.
An eigenvalue radius alone misses transient growth when the Jacobian
is nonnormal. The power norms are sampled at steps 1, 2, 4, 8, 16 and 32.

The dense oracle builds $W$ at the Nash face (Leduc uses PR #9's
$10^{-4}$ tremble). Masked approximations retain blocks within a
public history, within a rank-specific information set, or only on
the diagonal. Each transform is scaled to unit leading strategic
radius of $WK$ and tested with the same dimensionless single-mode
parameters at $\eta\omega_{\max}=8$. These are approximations to the
same oracle, with comparable tuning. They may preserve much of the
original slow spectrum. The inactive gradient relative to its
supported reference remains unchanged in every oracle. Approximate
preconditioning can still alter the gaps through the path the policy
takes, and the oracle's support and $K$ only describe the local game.

Online whitening separately approximates
$U\,\mathrm{diag}(s/\sqrt{\sigma_i^2+(.25s)^2})U^\top$
from the current conditional-critic Jacobian, with $s=\max(\sigma_1,.1)$.
It uses legal action probabilities above .01, references the most
probable action in each row and rebuilds every 250 steps. It uses the
published MMD parameters and consumes no Nash support or Nash values
in its updates. This left-SVD transform bounds amplification at four.
For nonnormal or off-equilibrium Jacobians, singular scaling and
eigenfrequency whitening address different quantities.

### Phase B results

Standard Leduc's 113-coordinate reference has frequency ratio 158.37
and strategic eigenbasis condition 215.63. The following radii quotient
out the equilibrium tangent and hold inactive probabilities fixed.
The full-state derivative on the right is evaluated at the same
trembled policy and magnet with inactive logits free. Since the full
operator leaves that reference, this is a one-step diagnostic.

| Preconditioner | Active frequency ratio | Active coupled radius | Peak sampled active power norm | Full one-step radius |
| --- | ---: | ---: | ---: | ---: |
| Dense oracle | 1.00 | .708496 | 61.3 | 1.817301 |
| Public-history block | 11.71 | .999090 | 181.9 | 1.000559 |
| Information-set block | 20.30 | .999698 | 159.8 | 1.000555 |
| Diagonal | 19.91, oscillatory modes only | 1.663084 | 48.5 million | 1.663327 |

The diagonal approximation introduces real modes so its oscillatory
frequency ratio does not characterize all strategic dynamics.
The dense oracle's 16-update fixed-face nonlinear check agreed with
linearization within $1.7\times10^{-11}$ for an initial perturbation
of norm $10^{-7}$. The whitened active radius therefore describes a
real local effect. Its large power norms and full-state radius explain
why that effect alone does not establish improvement of the full map.

Starting exactly at the trembled reference, the first step's inactive
logit changes alone shift the next active conditional critic by
3.21 in Euclidean norm. Dense whitening leaves 1.98 in transformed
units, versus .42 for the public-history mask and .40 for the
information-set mask. Conditional action values can change substantially
when the absolute probabilities involved are small because opponent
reach is normalized. The smallest strictly positive inactive gap at
the reference is .0004, giving a local decay factor of .999812 under
the oracle parameters. Some inactive reference actions have zero
gap. We also observed inactive rebounds under full dynamics.

No preconditioner sustained the Leduc gate in the one-second runs.
From near Nash the public-history block transiently reached
2.83–3.83 micro-BB/hand. At the end only one of those runs stayed near
that level. The dense oracle never got below 914 micro-BB/hand from its
near-Nash starts. From cold starts the oracle variants and the online
estimate all lost to unaccelerated tuned MMD and the CFR+ realization
average. Online whitening finished at .550–1.181 BB/hand and used
2,308–2,576 estimation critics and .183–.228 s on estimation per run.
Online whitening did improve the published map on Kuhn in the initial
control, confirming the gate in roughly 2.4–2.5k updates instead of
3.6–3.7k. The tuned unpreconditioned Kuhn map took 81–91 updates.

For Leduc, the four oracle diagnostics took 291 critic calls and
.196 s after constructing the reference. The reference construction
took .027 s. Full boundary verification cost 1,068 critics and 1.37 s
including its own face estimates. These are measured setup and
diagnostic costs, separate from the one-second iterative budgets.

## Frozen policy features in Kuhn

The frozen-feature experiment uses the existing policy trunk or the
existing joint trunk at fixed seeded initialization. It constructs
the linear readout design using canonical readout weights and the
actual model forward, with the sparse shortcut set to zero. SVD
fits the full-batch target logits while leaving the trunk frozen.
Singular truncation controls rank. The target magnet advances toward
the unprojected tabular update. An independent leave-one-out fit
diagnoses interpolation outside the fitted row set. The prior exact
sparse residual correction remains an oracle control in PR #9.

Both full-rank readouts represent all 12 enumerated Kuhn information
sets independently. All six tuned full-rank runs from uniform
confirmed the sustained threshold starting at update 84. The published
full-rank runs did so at update 3,656. The frozen joint feature
design has condition numbers 4.67–6.12 versus 158.55–164.35 for the
single-output policy design. It also needed smaller readout norms
and had a lower numerical error floor. Across the full-rank tuned
runs the maximum per-update logit error was at most $2.3\times10^{-10}$.
Every truncated rank-4 and rank-8 policy fit missed the threshold.

Leave-one-out final logit errors were large even for the full-rank
designs. Unbounded inactive logits contribute to the scale. The
full-rank experiment demonstrates exact interpolation on a tiny
enumerated design, separate from the exact residual control. It
does not establish policy generalization beyond those rows.

## Phase C

Neither mechanism passed the full-state standard Leduc gate.
The combined arm was therefore not run. The equal-budget Leduc
comparison keeps alternating CFR+ as the competitive reference.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python training/strategic_acceleration.py "$OUT/a-rps" rps --budget .30 --seeds 42 7
python training/strategic_acceleration.py "$OUT/a-perturbed" perturbed --budget .30 --seeds 42 7
python training/strategic_acceleration.py "$OUT/a-kuhn" kuhn --budget .35
python training/strategic_acceleration.py "$OUT/a-leduc" leduc --budget .75
python training/strategic_acceleration.py "$OUT/a-kuhn-cfr-recheck" kuhn --budget .35 --only cfr+
python training/strategic_acceleration.py "$OUT/a-leduc-long" leduc --budget 2.5 --weighted \
  --only cfr+ published tuned published-aa4-weighted published-aa16-weighted tuned-aa4-weighted tuned-aa16-weighted
python training/strategic_acceleration.py "$OUT/b-perturbed" perturbed --phase b --budget .3 --seeds 42 7
python training/strategic_acceleration.py "$OUT/b-kuhn" kuhn --phase b --budget .35
python training/strategic_acceleration.py "$OUT/b-leduc" leduc --phase b --budget 1
python training/strategic_acceleration.py "$OUT/boundary-leduc" leduc --phase boundary
python training/frozen_kuhn_least_squares.py "$OUT/frozen-kuhn" --steps 4500
python training/plot_strategic_acceleration.py "$OUT" "$OUT/leduc.svg"
```

Each timed arm runs serially on one thread on an AMD EPYC 9V74.
Timing varies with system scheduling and excludes compilation.
The full-rank frozen fit confirms both target operators on the
same uniform policy start across three feature seeds.

[Archived results](../results/strategic-acceleration/) · [Leduc plots](../results/strategic-acceleration/leduc.svg)
