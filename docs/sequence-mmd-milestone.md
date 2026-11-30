# Standard Leduc sequence-form dilated-entropy MMD

This is the final controlled sequence-form experiment following
[PR #9](https://github.com/rhalbersma/negamix/pull/9) and the independent
[Anderson and whitening sweep](https://github.com/rhalbersma/negamix/pull/10).
It uses their exact standard Leduc game and best-response meter. The NNUE
is frozen. The benchmark uses no Anderson or whitening.

## Source audit

OpenSpiel's `MMDDilatedEnt` stores realization plans, forms both bilinear
payoff products, and adds child entropy-adjusted continuation values
before computing each local softmax. It penalizes weight-one dilated
entropy directly and has no moving magnet. Its `get_gap` computes the
regularized game gap. Its alpha-zero Nash example uses the average.
The source tests include a one-step matrix update and QRE checks against
Gambit for small games. This audit uses source and independent algebraic
checks. It did not run the OpenSpiel binary.
[OpenSpiel solver at the audited revision](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/mmd_dilated.py) · [OpenSpiel tests](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/mmd_dilated_test.py) · [OpenSpiel average-policy example](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/examples/mmd_nash_example.py)

Sokota et al. App. C and G.3 specify the weight-one sequence-form QRE
objective, the bottom-up prox and the default $\eta=\alpha/\max|A_{ij}|^2$.
The paper’s moving-magnet behavioral experiments in App. H.5 provide the triple
$(.1,1,.05)$ transferred here. The fixed-QRE result does not supply
a Nash last-iterate theorem for that transfer. Farina, Kroer and
Sandholm (2019), Proposition 1 and Theorem 4, derive local prox
decomposition with continuation terms and discuss optimistic OMD.
Fan, Kroer and Farina (2024), Lemma 5.1, prove strong convexity for
weight-one dilated entropy in the treeplex norm and analyze OMD.
Those norm results do not bound the particular slow Nash eigenmode
measured here.
[Sokota et al.](https://openreview.net/pdf?id=DpE5UYUQzZH) · [Farina, Kroer and Sandholm (2019)](https://proceedings.neurips.cc/paper_files/paper/2019/file/b030afbb3a8af8fb0759241c97466ee4-Paper.pdf) · [Fan, Kroer and Farina (2024)](https://www.mit.edu/~gfarina/2024/neurips24_dilent/neurips24_dilent.pdf)

## Bregman update and the two geometries

For a DGF $\psi$ on feasible strategy set $X$, use the payoff-maximizing
prox
$\arg\max_{x\in X}\left(\eta\langle g,x\rangle-D_\psi(x,x_t)-\eta\alpha D_\psi(x,m_t)\right)$.
Set $u_t=\nabla\psi(x_t)$ and $v_t=\nabla\psi(m_t)$ modulo equality
normals. For relative-interior solutions its dual form is

$$
u_{t+1}=\frac{u_t+\eta(g_t+\alpha v_t)}{1+\eta\alpha},
\quad v_{t+1}=(1-\gamma)v_t+\gamma u_{t+1},
\quad x_{t+1}=\nabla(\psi+\iota_X)^*(u_{t+1}).
$$

In the existing behavioral update $g_I$ is the exact action value
averaged over opponent and chance reach **conditional on reaching**
information set $I$, with the current policy as continuation. Each
information set solves its own simplex prox. Putting weight $w_I$ on
simplex negative entropy gives dual logits $w_I\log\pi_I$ modulo
constants, so in ordinary logits $\eta_I=\eta/w_I$ and
$\alpha_I=\alpha w_I$. This leaves $\eta_I\alpha_I=\eta\alpha$ and
leaves the conditional critic unchanged. The benchmark holds the
behavioral comparator at weight one.

In sequence form $x_{Ia}=x_{p(I)}\pi_I(a)$ and
$\psi(x)=\sum_{I,a}x_{Ia}\log(x_{Ia}/x_{p(I)})$. The Bregman distance is
the sum of local KL terms weighted by the **candidate's own
realization** $x_{p(I)}$. Feedback is $(Ay,-A^\top x)$ in Negamix's
seat-0-maximizing sign convention. Chance and opponent realization are
already in that product. There is no normalization by information-set
reach. Each sequence coefficient initially contains terminal payoff
entries. The recursive prox then computes its continuation under the
**new** policy, with the descendant entropy and dual terms.

The entropy gradient is represented by $\log\pi_I(a)$. Its difference
from the direct derivative, $\log\pi_I(a)+1-\#\text{ child information
sets}$, is a flow-constraint normal on the affine treeplex. Descendant
soft values are summed into their own parent sequence. At each row the
unit-temperature softmax of the resulting dual scores gives the local
policy, and log-sum-exp is the contribution to its parent. A top-down
pass forms the plans. The cold benchmark reuses Negamix's existing
`soft_reply` and `realization`. For the measured local active face,
constrained actions keep their trembled conditional probability and
the softmax allocates the remaining mass.

The fixed arm uses $v=0$ and $\gamma=0$, equivalent to the penalty
$\alpha\psi$ up to a constant. Its magnet is the entropy maximizer over
the treeplex. The moving arm starts from the dual of local uniform
behavior and averages **dual** coordinates. A moving dual magnet is
not generally a row-wise interpolation of behavioral logits after
decoding. The optimistic control uses
$u_{t+1}=u_t+\eta(2g_t-g_{t-1})$, with the first predictor set to $g_0$
and the same sequence prox. It needs one new joint payoff gradient
per update and stores the previous one.

## Local spectrum and boundary

Use the same $10^{-4}$-tremble Nash reference as PR #9. Impose its
inactive conditional probabilities as linear equalities on each
player's realization plan. Let $B$ span the feasible tangent and
$H=B^\top\nabla^2\psi B$. The Hessian quadratic form sums
$(dx_{Ia}-\pi_I(a)dx_{p(I)})^2/x_{Ia}$. With $G$ the skew bilinear payoff
operator, $K=H^{-1/2}B^\top G B H^{-1/2}$ is skew, and the strategic
kernel in entropy-normalized dual coordinates has this same matrix.
This is the normalization of the analyzed DGF, without a whitening
preconditioner. Simultaneous moving MMD has coupled blocks
$P=c(I+\eta K)$ and $M=(1-c)I$, where $c=(1+\eta\alpha)^{-1}$. The
bottom blocks are $\gamma P$ and $(1-\gamma)I+\gamma M$.

The same 113 active coordinates give 56 nonzero frequency pairs and
one neutral mode. Sequence-form frequencies span **0.00019645–0.123224**
in native chip units, a ratio of **627.27**, versus **158.37** for the
conditional-Q derivative. This is a comparison between two operators
on the same reference face, with different payoff feedback and entropy
geometry. The nonlinear directional derivative agreed with the
sequence-form kernel to $3.7\times10^{-12}$.

| Sequence-form operator | Dimensionless parameters $(\eta\omega_\max,\alpha/\omega_\max,\gamma)$ | Predicted transverse factor | Measured modal factor |
| --- | --- | ---: | ---: |
| Moving, published behavioral rates | (.012322, 8.11529, .05) | .999999999478 | .999999999478 |
| Moving, active-face minimax | (.510468, .241017, .054969) | .999999281082 | .999999280470 |
| Optimistic, active-face minimax | (.576767, 0, 0) | .999999577268 | .999999567480 |

The local fits measure leading left-mode amplitude along an 80-step
nonlinear orbit with inactive probabilities held fixed. The estimated
moving minimax factor still has an asymptotic modal half-life of
roughly 964,000 updates. The 271 inactive coordinates include seven
with best-response reduced gaps below $10^{-7}$ at this reference.
The maximum such gap is .50127 chips. These are unnormalized
sequence-payoff coefficients with optimized descendant continuations.
At constant feedback the section of dual state parallel to the common
policy and magnet drifts at $\gamma\eta g/(\gamma+\eta\alpha)$. For a
strict reduced gap the corresponding conditional odds decay once
continuation scores settle. That premise need not hold off the face.
Cold spectral moving MMD still finished with maximum probability
.506–.629 on reference-inactive actions and maximum realization
mass .419–.524 there. These maxima use the reference support and do
not assert that every such action has a strict gap in every equilibrium.

At the interior fixed-$\alpha=.1$ QRE, the 384-coordinate frequency
ratio was **1.17 million**. The penalty adds contraction to every mode.
Published-rule and .1-step fixed MMD had predicted factors .987246461
and .990317029. Measured factors were .987246461 and .990317029 at
the separately converged QRE reference. The regularized gap there
was at numerical precision, with ambient dual residual below
$7.3\times10^{-11}$.

## Equal-wall cold-start benchmark

Each arm ran for 2.5 s on one CPU thread from uniform and randomized
starts 42 and 7, with exact seat-averaged exploitability evaluated
every update. All realization averages use iteration weights $t+1$.
The sustained gate requires at least 100 consecutive exact evaluations
at or below $10^{-6}$ BB/hand and persistence through the end of the
run. Compilation and local spectral diagnostics were outside the wall
budget. The
published fixed rule uses $\alpha=.1$ and $\max|A_{ij}|=.866667$ for
this rank-aggregated sequence matrix. The step-transfer fixed arm
keeps the same QRE target with $\eta=.1$ to isolate step size.

| Method | Updates | Best current (mbb/hand) | Final current (mbb/hand) | Final average (mbb/hand) | Sustained |
| --- | ---: | ---: | ---: | ---: | --- |
| Alternating CFR+ | 55,221–56,579 | .193–.334 | .525–.837 | .000141–.000379 | Average, 3/3 |
| Conditional-Q published | 25,847–26,288 | 1.30–4.94 | 4.53–11.04 | 1.29–4.47 | 0/3 |
| Conditional-Q face minimax | 21,781–24,227 | .60–4.22 | 2.20–261.44 | .70–17.96 | 0/3 |
| Sequence fixed, published rule | 34,300–35,623 | 694.33–695.37 | 695.425 | 695.426–695.427 | 0/3 Nash |
| Sequence fixed, .1 step | 34,440–35,581 | 694.43–695.37 | 695.425 | 695.427–695.428 | 0/3 Nash |
| Sequence moving, published transfer | 34,672–36,405 | 84.85–129.58 | 137.92–201.10 | 30.85–35.53 | 0/3 |
| Sequence moving, face minimax | 32,362–33,076 | 3.46–4.68 | 19.77–23.88 | 11.72–16.47 | 0/3 |
| Sequence optimistic, face minimax | 32,400–35,441 | 1.23–5.39 | 13.28–30.10 | 2.76–5.53 | 0/3 |

CFR+ fully confirmed its average gate in .716–1.472 s. Neither its
current strategy nor any Nash-target MMD/optimistic policy or average
sustained the gate. Both fixed arms reached a regularized full
saddle gap of at most $8.9\times10^{-16}$ chips. Their common
unregularized score of 695.425 mbb/hand reflects the chosen QRE target.

See the raw counts for each run. Sequence feedback costs two sparse
payoff products per joint evaluation, including the terminal
feedback evaluation. Decoding costs one recursive prox and one
realization pass per seat. Scoring current and average costs four BR
passes per recorded update, including evaluations omitted from the
sampled CSV. The conditional critic evaluates both seats in one call.
CFR+ costs two alternating seat updates per iteration in addition
to scoring. QRE verification and moving-anchor probes are charged
separately in the counts and included in wall time. For example,
sequence moving face minimax used 64,726–66,154 payoff products,
65,066–66,502 prox seat passes and 129,452–132,308 BR seat passes.
CFR+ used 110,442–113,158 seat updates plus 220,888–226,320 BR passes.
The Nash spectral estimates and controlled nonlinear checks took
about .51 s, with 323 joint payoff evaluations. The independent
QRE reference and spectral checks took about .42 s.

The published-rule fixed solver, moving transfer and CFR+ use no Nash
reference in their updates. Both face-minimax tunings use the LP
reference offline. The latter are oracle-calibrated performance
controls. The slower sequence-form frequencies and adverse cold-start
behavior give no evidence of a competitive Nash improvement.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python training/sequence_mmd_milestone.py "$OUT/runs" --budget 2.5
python training/sequence_mmd_milestone.py "$OUT/qre" --qre-only
python training/plot_sequence_mmd_milestone.py "$OUT/runs/curves.csv.gz" "$OUT/comparison.svg"
PYTHONPATH=training python -m unittest test_sequence_mmd_milestone test_sequence_mmd test_spectral_control
```

[Archived summaries and trajectories](../results/sequence-mmd-milestone/) · [Log-scale plot from uniform](../results/sequence-mmd-milestone/comparison.svg)
