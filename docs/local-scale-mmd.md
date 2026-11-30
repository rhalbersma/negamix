# Locally normalized dimensionless MMD

The benchmark uses the existing exact conditional-Q critic and standard
Leduc rules. Policy and magnet use orthonormal zero-sum coordinates on
each legal-action simplex. Write $g_I=H_I^\top Q_I$, where the columns
of $H_I$ are an orthonormal basis of the simplex tangent. State decoding
uses the softmax of $H_I z_I$. The simultaneous update is

$$
z_I^+=\frac{z_I+u\,g_I/s_I+v\,m_I}{1+v},
\qquad m_I^+=m_I+\gamma(z_I^+-m_I).
$$

Here $u,v,\gamma$ are dimensionless and shared. Locally
$\eta_I=u/s_I$ and $\alpha_I=v s_I/u$. The effective magnet coupling
$\eta_I\alpha_I=v$ is constant across rows. Multiplying
$Q_I,B_I,s_I$ by a positive scalar and the squared statistics by its
square leaves the corresponding update identical. Centering removes a
common action-value offset. The local identity concerns the input to
one update. The game test rescales all payoffs together.

## Scale rules and invariance

- **Range** uses $s_I=B_I$. The enumerator propagates min/max terminal
  payoffs through each continuation, respecting card feasibility
  and taking the envelope over opponent ranks. It gives ranges
  1 in perturbed RPS, 1–4 in Kuhn and 9–26 chips in Leduc. A zero
  range suppresses the strategic force and retains the magnet update.
- **RMS** starts $r_I$ at $B_I^2$ and updates
  $r_I^+=.95r_I+.05\operatorname{mean}_a(g_{I,a}^2)$, with
  $s_I^+=\sqrt{r_I^++(.05B_I)^2}$. The action mean is over all
  supported actions, including the removed gauge direction's zero
  contribution. The floor bounds the step even if the force vanishes.
- **AdaGrad** starts $r_I$ at zero, accumulates that same mean square,
  and uses $s_I^+=\sqrt{B_I^2+r_I^+}$. The statistic has no forgetting.
- **Susceptibility** uses the squared Frobenius norm of a block row of
  $J=D_zg$. The deployable estimates average the row-wise squared
  norms of $Jv$ over one or four Rademacher probes. Each central finite
  difference uses two exact full joint critic evaluations at logit
  offsets $\pm 10^{-4}v$. Both estimates use a .95 EMA of these sampled
  squared norms, update every 64 iterations and use the RMS floor.
  The exact oracle uses columnwise central differences.

Range has zero dynamic scale scalars and each other rule has one
per information set, in addition to the logits and magnet. In Leduc,
288 float64 scale statistics cost 2,304 bytes. The static range table
costs the same. The susceptibility probes need transient vectors and
full game enumeration, even though the retained state is local.

The 96-update invariance checks used payoff multipliers .01, 1 and 100,
identical initial conditions and identical probe signs. Leduc rescales
terminal utilities and the sparse payoff matrix. Kuhn uses the linear
rescaling of the enumerated conditional critic and exact BR payoff.
Independent common action offsets were added before projecting each
action row. Across every game and rule, the largest discrepancy over
policy, magnet, normalized exploitability, normalized scale and normalized
squared statistics was $5.82\times10^{-11}$. Separate tests derive each
statistic and update from independently rescaled local inputs.

## Active spectrum and augmented dynamics

Leduc uses PR #9's same $10^{-4}$-tremble reference with 113 active
coordinates and one Nash-family neutral mode. Kuhn uses the archived
.1-bluff equilibrium. Below, the RMS, AdaGrad and deployable probe
scales are held at their separately timed cold-pilot snapshots when
forming $S^{-1}J$. The oracle columnwise norms use the reference
active face. The numerical minimax search uses an identical parameter
box for all spectra within each game.

| Leduc fixed scales | Frequency range | Ratio | Minimax transverse radius | Peak power norm at minimax |
| --- | ---: | ---: | ---: | ---: |
| Original conditional Q | .018994–3.00802 | 158.37 | .999988316 | 12.28 |
| Range | .001167–.130470 | 111.82 | .999976450 | 16.72 |
| RMS snapshot | .022138–1.99413 | 90.08 | .999963721 | 13.38 |
| AdaGrad snapshot | .000722–.069737 | 96.61 | .999968450 | 10.65 |
| Exact susceptibility oracle, floored | .008442–.977236 | 115.75 | .999978015 | 7.41 |
| One-probe snapshot | .012144–1.14837 | 94.56 | .999967078 | 11.64 |
| Four-probe snapshot | .012500–1.17569 | 94.05 | .999966720 | 11.15 |

The original force frequencies are in native payoff units. The
normalized frequencies and update controls are dimensionless.
Active-face real parts were below $10^{-11}$ in magnitude. Sampled
powers use exponents 1, 2, 4, 8, 16 and 32, including the neutral
direction. The archive stores the full complex spectra, scale vectors,
matrix commutator norms, applied and optimized parameters, both coupled
radii and neutral counts. In perturbed RPS the ratio stays one.
For the tested Kuhn face, the raw ratio is 1.164, range gives 1.171,
the floored susceptibility oracle gives 1.229, and the two probe
snapshots give 1.500 and 1.342. The exact susceptibility oracle
therefore offers no universal conditioning improvement.

We also differentiate the complete map $(z,m,r)$ in coordinates
$r/B^2$. For RMS and AdaGrad, the row statistic derivative is
proportional to $g_I^\top D_zg_I$ and vanishes at active indifference.
For a probe refresh we differentiate the seeded squared JVP, including
its effect on the current denominator. Between refreshes the statistic
is constant. The archive measures the one-step Jacobian and one
64-update repeated-seed cycle on a fixed face reference. Actual cold runs
use fresh probes. The cycle describes a frozen-reference diagnostic.

The restricted equilibrium has a steady RMS statistic of zero, so its
asymptotic fixed-face scaling returns to $.05B_I$ and the static
frequency ratio. The better RMS snapshot ratio is therefore transient.
AdaGrad gains one neutral direction per active row. On Leduc's face,
the augmented transverse factors at the cold-selected controls were
.99998421 for RMS, .99999995 for AdaGrad, .99999778 for a seeded
one-probe refresh and .99999690 for a seeded four-probe refresh.

In the full trembled Leduc map, policy and magnet move at the reference.
Its 271 reference-inactive actions have gaps relative to their best
supported action spanning $[-22,0]$ chips. The full one-step Jacobian
radii were 1.0000025 for static range and 1.0000139, 1.0005921, 1.0021197,
1.0007498 for RMS, AdaGrad, one probe and four probes respectively.
Directional finite differences checked the augmented Jacobians, with
the largest Leduc discrepancy below $3.9\times10^{-6}$. These radii
describe a derivative at a moving reference. Positive cold-start
inactive rebound is directly observed. For example, all three tuned
four-probe runs ended with a reference-inactive action rounded to
probability one. A fixed strictly negative action gap and scale would
instead give common policy/magnet log-odds drift
$\gamma u(Q_a-Q_b)/(s_I(\gamma+v))$. Off the face, the gaps and scales
change.

On the full Leduc reference the median relative error in squared
block-row norms across 16 seeded estimates was 1.054 for one probe
and .561 for four. The full exact block rows need 768 joint critic
calls. The 113-coordinate exact active block rows need 226. The
complete Leduc spectral suite, including second differences for
adaptive statistics and validation, used about 11.2k joint critic
calls and 5 seconds outside the timed benchmark.

## Cold-start ladder and cost

The predeclared common triples were $(.10,.10,.05)$ and $(.35,.15,.20)$
in all games. A separate nine-triple pilot selected each tuned
cold configuration using geometric-mean tail exploitability from
held-out start 123 over 768 updates. The numerical local minimax
search above is independent of that cold selection. Main runs use
the existing exact starts and budgets (.30 s perturbed RPS, .35 s
Kuhn, 2.5 s Leduc). Every step scores the current policy and the
linearly weighted realization average. A sustained gate requires
100 consecutive scores at or below $10^{-6}$ and persistence through
the end of the run. Times exclude compilation and pilot work.
The archived comparator runs use the same benchmark conventions.

- **Perturbed RPS.** Common-1 one-probe passed in 333–357 updates,
  confirmed at about 16 ms on both starts. Common-1 RMS and four
  probes also passed. The archived optimized global map passed in
  58–64 updates. Published global MMD and CFR+ missed within .30 s.
- **Kuhn.** Common-1 RMS and both probe rules passed. Tuned one-probe
  passed in 311–329 updates, confirmed in 31–34 ms. The archived
  optimized global map passed in 81–91 updates (about 9 ms).
  Published MMD needed 3,610–3,709. CFR+ missed the .35 s gate.
- **Leduc.** All 45 simultaneous normalized runs missed the
  current and average gates. In the archived 2.5 s control, CFR+
  passed on all three realization averages, ending at
  .141–.379 micro-BB/hand. At 256 seat-equivalent payoff traversals,
  the best normalized current outcome per start was still
  46–51 mbb/hand. CFR+ current scored 14–29 mbb/hand and its
  realization average scored 4.51–6.01 mbb/hand. This short
  control charges derivative work against the same budget.

| Standard Leduc method | Final current (mbb/hand) | Final average (mbb/hand) | Current / average gate |
| --- | ---: | ---: | --- |
| CFR+, archived | .525–.837 | .000141–.000379 | 0/3 / 3/3 |
| Published conditional Q, archived | 4.53–11.04 | 1.29–4.47 | 0/3 / 0/3 |
| Optimized global conditional Q, archived | 2.20–261.44 | .70–17.96 | 0/3 / 0/3 |
| Sequence-form moving minimax, archived | 19.77–23.88 | 11.72–16.47 | 0/3 / 0/3 |
| Range, pilot-selected | 297.35–463.20 | 71.79–91.14 | 0/3 / 0/3 |
| RMS, pilot-selected | 171.85–797.57 | 21.95–106.89 | 0/3 / 0/3 |
| AdaGrad, pilot-selected | 388.79–622.31 | 103.44–221.22 | 0/3 / 0/3 |
| One probe, pilot-selected | 8.41–87.43 | 3.20–31.87 | 0/3 / 0/3 |
| Four probes, pilot-selected | 103.82–212.63 | 3.03–29.71 | 0/3 / 0/3 |
| Alternating range, separate control | 228.59–409.16 | 64.98–71.92 | 0/3 / 0/3 |

One joint critic evaluation counts as two seat-equivalents.
Alternating range re-evaluates the joint critic after seat 0 and
charges both evaluations per iteration. Main tuned one-probe runs
used 384–402 additional joint derivative evaluations in .048–.049 s
per start. Four probes used 1,392–1,456 in .148–.151 s. Scoring
traversals are independently counted. The archive includes the pilot
costs, all treatment durations, derivative counts, and trajectories.
The primary clock includes one duplicate policy decode per update.
A separate 2.5 s throughput recheck reused the already decoded policy
and repeated tuned RMS and both probe rules. Its best current score
was 5.66 mbb/hand and none of its nine runs passed either gate. The
fixed-work control provides a
separate comparison without using throughput as the deciding metric.
[Archived CFR+ and global controls](../sequence-mmd-milestone/) · [Small-game controls](../strategic-acceleration/)

## Disruption and recovery

Normalized methods that sustained the gate on the small-game fixed
trees qualified for recovery testing. The winner per method was chosen
by worst-start confirmation time. The intervention begins at update
2,200 with recovery monitored through 5,200. It affects seat 0's
selected root policy in perturbed RPS and two root ranks in Kuhn.
We separately reset the local statistic, set the magnet to the
current policy, reset the complete local state to the uniform
blueprint, and substitute an approximate evaluator for 24 steps.
The matrix approximation rounds selected payoffs to quarters.
The Kuhn approximation evaluates the selected root infosets using
blueprint continuations. Every intervention is matched to an
uninterrupted orbit. CFR+ uses regret-only and complete resets plus
the same approximate evaluations, with no direct counterpart to
a separate magnet. The CFR+ recovery traces compare **current**
policies. Recovery times use each baseline's own pre-event current
score, a micro-unit floor and 100-evaluation persistence.

Single statistic and magnet resets produced no meaningful excess
exploitability in the converged small-game adaptive runs. Kuhn
full local-state resets recovered in 316–408 updates, and the
approximate-continuation runs in 258–638 after restoration. Their
peak excesses reached .092 and .142 ante/hand respectively.
The analogous CFR+ approximate-continuation runs had no sustained
current-policy recovery in the horizon. In perturbed RPS the
one-probe approximate-continuation test needed 1,893–1,912 updates
after restoration. A strategy near equilibrium can tolerate a scale
reset while remaining sensitive to a changed continuation. The
archive stores peak transient costs, recovery times and final retained
progress. Leduc failed the fixed-tree and short-work qualification,
so recovery tests ran only in the two small games. These experiments
perturb exact tabular updates and implement no search or resolving.

## Decision

Local normalization partially compressed the tested Leduc spectrum
but failed the cold-start work and wall-clock criteria. Alternating
CFR+ remains the tabular foundation for Negamix. The NNUE stayed frozen.
The archive preserves this result alongside the earlier milestones.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for game in perturbed kuhn leduc
do
  python training/local_scale_mmd.py "$OUT/$game" "$game"
  python training/local_scale_mmd.py "$OUT/$game-diagnostics" "$game" \
    --diagnostics-only --use-pilot "$OUT/$game/pilot.json"
done
python training/local_scale_mmd.py "$OUT/leduc-alternating" leduc \
  --use-pilot "$OUT/leduc/pilot.json" --alternating
python training/local_scale_mmd.py "$OUT/leduc-throughput" leduc \
  --use-pilot "$OUT/leduc/pilot.json" --only-tuned rms probe1 probe4
python training/local_mmd_short.py "$OUT/leduc/pilot.json" "$OUT/short.json"
python training/local_mmd_recovery.py "$OUT/perturbed/summary.json" "$OUT/perturbed-recovery"
python training/local_mmd_recovery.py "$OUT/kuhn/summary.json" "$OUT/kuhn-recovery"
PYTHONPATH=training python -m unittest test_local_scale_mmd test_strategic_acceleration
```

[Archive and log-scale plots](../results/local-scale-mmd/)
