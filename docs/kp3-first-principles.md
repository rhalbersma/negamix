# KP3 first principles: the simplest efficient autonomous neural self-play learner

This report follows `docs/autonomous-kp3-selfplay.md` (K series) and `docs/autonomous-kp3-variance-reduction.md`
(#153). The question here is narrower: what is the simplest computationally efficient learner that reaches KP3
equilibrium from self-play? Should the current pipeline be kept or abandoned? The pipeline is sampled
counterfactual values (CFVs), then optimistic Hedge, then target logits, then 32 Adam steps, then exact head
closure, then a separate average-network fit.

Code:
- `training/kp3_fp.py`: estimators S0–S4, tabular update rules, runner and metrics.
- `training/kp3_fp_neural.py`: R1–R4, a NeuRD-form logit-gradient learner.
- `training/kp3_fp_audit.py`: the audit.
- `training/kp3_fp_experiments.py`: the stages.
- `training/kp3_fp_report.py`: tables and plots.
- Tests: `training/test_kp3_fp.py`, 8 tests, all passing.

Archive: `results/calibration/kp3-first-principles/` (README there).

**Units and gates.** Exploitability is half-NashConv in native chips, the same function as the K series,
cross-checked against the independent generic-tree best response. The thresholds are 100 m, 10 m, 1 m and
0.2473 m (the LP-equilibrium variance reference).

"Sustained" means the first checkpoint from which 32 consecutive checkpoints stay below the threshold. The
checkpoints are:
- full-width runs: every iteration, or every 4 iterations at 20k iterations;
- sampled runs: about 4096 checkpoints evenly spaced over the run, which is every 4 iterations, i.e. 4096 games at
  B = 1024.

This window is much shorter than the K-series gate (32 checkpoints × 524k games). The numbers are therefore NOT
certification claims. They are efficiency comparisons under one common rule. Where seeds are given, the table
reports the worse seed. "—" means the threshold was not reached within the budget.

**Contracts.** Only the strict rows are (0,0).
- S0 (full-width exact CFVs), S1 (chance sampling with action enumeration) and S2 (external sampling) are labelled
  diagnostics outside (0,0). They enumerate alternative actions.
- S3 (outcome sampling) and S4 (S3 plus recursive action control variates) use sampled trajectories only.
- The observers (exact best response, the tabular realisation-weighted accumulator for neural runs) never feed a
  learner.

The "average" of a neural run is that observer-side tabular accumulator of the neural current policies. It
enumerates the 12 infosets, so it is not a deployable strict neural artefact. The deployable neural policies are
the current network and its Polyak (linear-weight parameter) average, reported as "deploy".

## 1. Audit of the K-series learner (`kp3_fp_audit.py`, `audit/audit.json`)

**A1 Counterfactual values.** `cfv_exact` was checked against a finite-difference derivative of the exact
expected payoff with respect to unnormalised behaviour weights, divided by own reach. Max error 7e-11 at the
uniform, random and equilibrium profiles. Chance (1/6) and opponent reach are included; own reach is excluded.
Correct.

**A2 Outcome-sampling estimator** (eq. E2, ε = .02, B = 4096). Exact moments by enumerating all 30 episodes. The
bias of the centred signal is ≤ 4e-17 at every profile; the per-infoset baseline shift is action-independent and is
removed by centring. Correct. Per-round noise SD of the centred signal at equilibrium is up to 0.072 per entry. The
optimistic step 2g_t − g_{t−1} carries √5× that: SD 0.16 logits per round at η = 1. Signal-to-noise per infoset is
7–8 (median) at uniform or random profiles but only 0.58 at equilibrium. Mixed infosets have zero signal there.

**A3 Units.** `half_nashconv` matches the independent generic-tree best response to machine precision. The game
value is −1/18.

**A4 Update sign and scale.** Optimistic Hedge with exact CFVs converges in the last iterate (§2), so the sign,
centring and predictor are right. η = 1 applied to raw CFVs is a sensible step: the deterministic optimum is
η = 2–4, and η = 8 diverges in the current iterate.

**A6 Realisation-weighted averaging.** The payoff of the behavioural average against a fixed opponent equals the
weighted mean payoff of the iterates to 1.7e-16 (Kuhn's theorem check). Correct.

**A5 Why a certified equilibrium is destroyed quickly.** The test is tabular optimistic Hedge started at the LP
equilibrium (pure actions as logits ±12).

| signal | η | after 1 round | 8 | 64 | 1024 |
|---|---|---|---|---|---|
| exact (bias test) | 1 | 3.2e-6 | 1.7e-6 | 9.5e-7 | 4.6e-9 |
| sampled, 8 seeds (mean) | 1 | 6.4 m | 8.2 m | 16 m | 21 m |
| sampled | 0.1 | 0.64 m | 0.85 m | 1.9 m | 6.6 m (still rising) |

With exact signals the equilibrium is a fixed point: there is no systematic bias in the strategic rule. Sampled
signals push the policy off it in one round, by an amount proportional to η. The fluctuation then accumulates
towards a stationary floor of tens of m. Two things cause this:
- mixed infosets have zero restoring signal at equilibrium, while the noise is not zero;
- the game restores along the equilibrium-family direction β_K − 3α_J only weakly.

So the tabular destruction is constant-step noise, not bias. For the NNUE learner a second, systematic component
comes on top. #153 §5.3 found Adam-only K3 fails with *exact* CFVs (1.80 / 3.99 m), with a strongly
autocorrelated projection residual. We reproduce the mechanism directly (§4): with a direct logit gradient, Adam
stalls the current iterate even under full width (R1: 192 m, R3: 2.9 m), while plain SGD converges to 1e-8. Adam's
per-parameter normalisation turns a small, noisy strategic step into a fixed-size parameter step. The strategic
step size is then set by lr, not by η·advantage.

**Verdict.** The estimator, the update, the averaging and the evaluation are mathematically correct. The
inefficiency comes from three choices: constant steps on noisy signals; Adam with iterative target fitting (which
introduces bias that exact head closure then has to remove); and a separate average network (an extra fitting
loop).

## 2. Deterministic full-width ceiling (S0, tabular R0; labelled diagnostic, `s0-ceiling/`)

Iterations to sustained crossing, from uniform. Each iteration evaluates 30 terminal histories. Step sizes were
selected on a small grid.

| rule | cur 10 m | cur 1 m | cur 0.2473 m | avg 1 m | avg 0.2473 m | final cur (20k it) |
|---|---|---|---|---|---|---|
| optimistic Hedge η=4 | 52 | 72 | **88** | 120 | 240 | 0 |
| optimistic Hedge η=2 | 176 | 280 | 380 | 220 | 424 | 6e-17 |
| optimistic Hedge η=1 (K-series rule) | 648 | 1204 | 1548 | 596 | 1076 | 6e-17 |
| MMD η=4, α=.1, magnet EMA γ=.05 | 116 | 192 | 232 | 472 | 944 | 2e-16 |
| MMD η=1, α=.1, γ=.05 | 184 | 368 | 428 | 776 | 1560 | 1e-16 |
| MMD, fixed uniform magnet (α=.1 / .02) | — | — | — | — | — | 111 / 12.5 m (QRE bias) |
| predictive discounted CFR+ | 740 | 788 | 812 | 648 | 716 | 2e-16 |
| CFR+ (simultaneous, linear avg) | — | — | — | 12,624 | — | 78 m |
| Hedge (any η) | — | — | — | — | — | avg plateau 2.7 m |
| replicator dynamics | — | — | — | — | — | avg 9–30 m |

With 2.6k terminal evaluations (88 × 30), exact optimistic Hedge or MMD with a moving magnet reaches the 0.25 m
reference in the current iterate in well under a second. With a fixed magnet, MMD converges to a biased
regularised equilibrium (QRE), so the magnet must move. Plain Hedge and replicator dynamics cycle. The LP
equilibrium is never used as a training target.

## 3. Literature (from knowledge — flagged)

Web access worked, but only one abstract was fetched (MMD, arXiv 2206.05825). It confirms the "competitive with
CFR in tabular settings" claim and gives no Kuhn numbers. Everything else below is from memory and was not checked
against the papers. No published curves were digitised.

| method | small-game evidence | feedback / enumeration | exploitability convention | notes |
|---|---|---|---|---|
| NeuRD (Hennes et al., AAMAS 2020) | Kuhn, Leduc, Goofspiel | all-actions advantages; OpenSpiel's `neurd` solver uses full-tree CFVs | NashConv (OpenSpiel) | softmax-bypass gradient; **logit threshold** essential with function approximation; tabular NeuRD = Hedge |
| NFSP (Heinrich & Silver 2016) | Kuhn, Leduc, LHE | trajectory-only (DQN + supervised average) | NashConv / exploitability | slow: ~10⁶–10⁷ episodes for 10⁻²-level Leduc exploitability; separate average net |
| MMD (Sokota et al., ICLR 2023) | Kuhn, Leduc and others (tabular); Dark Hex, phantom TTT (deep) | full feedback for tabular; sampled RL (PPO-like) for deep | (half-)NashConv per OpenSpiel | linear last-iterate convergence to QRE; moving magnet → Nash |
| R-NaD / DeepNash (Perolat et al. 2021, 2022) | Kuhn, Leduc (2021, full feedback); Stratego | sampled trajectories, v-trace, NeuRD with clipping, iterated magnets | NashConv | last iterate; heavy machinery (critic, v-trace) |
| stochastic last-iterate (e.g. Abe et al. 2023–24, mutation/perturbed MWU) | small matrix and EF games | noisy feedback | gap / exploitability | slow polynomial rates under noise; diminishing steps |
| DREAM / ESCHER (2020 / 2023) | Leduc, larger | outcome sampling plus learned baselines (DREAM); no IS (ESCHER) | exploitability | deep CFR family; average net |

Budgets are not comparable as published. Most tabular results use full-width feedback (our S0). Exploitability is
reported variously as NashConv (= 2× our half-NashConv) or as the average of the two best-response gains (= ours).

**Selection.** The simplest established learner that matches every requirement of this task is **NeuRD with a
logit threshold and an MMD-style magnet regulariser**:
- a direct logit gradient with no target-fitting loop;
- plain SGD;
- last-iterate convergence with full feedback;
- the magnet is an EMA copy of the network parameters, the R-NaD idea without v-trace or a critic.

For KP3 the learner uses sampled counterfactual values instead of a learned critic, so no extra value heads are
needed. Faithfulness check: R1 (free neural logits, SGD, lr = η) reproduces tabular Hedge, optimistic Hedge and
MMD exactly under full width (test `test_r0_r1_full_width_exact`, 200 iterations, 1e-12). Under sampling the two
follow the same stream until a rounding difference flips a sampled action.

## 4. Representation ladder (NeuRD-MMD, `representation-ladder/`)

The update is one SGD step per strategic iteration on
`loss = −Σ z(I,a)·sg(A(I,a)) + α/2·Σ_{I in batch}(z_c − sg(z_magnet))²`.
The magnet follows the parameter EMA (γ = .05) and the NeuRD logit threshold is |z_c| ≤ 8.

The strategic step η is kept distinct from the optimiser lr. Either lr = η / mean NTK self-influence ("ntk") or
lr = η / λ_max of the centred-logit NTK ("ntkmax"), both computed at initialisation.

Centred-logit NTK at initialisation:

| | R1 | R2 (one-hot + linear, shared bias) | R3 (MLP 12–32–2) | R4 (NNUE, 44,888 params) |
|---|---|---|---|---|
| self-influence | 1 | 2 | 3.4 | 1.6 |
| λ_max | 1 | 13 | 28 | — (ntkmax needed) |
| condition number | 1 | 13 | 50 | — |

Full-width S0 results, iterations to a sustained crossing of the current iterate (seed 0):

| arm | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| no threshold, lr=η/ntk, MMD η=1 | **426** to 0.25 m | 1 m not reached (13 m final) | NaN | — |
| + logit threshold 8 (one factor) | 426 | 1762 | 764 | final 47 m (lr=η/ntk too large) |
| + threshold, lr=η/λ_max | 426 | not converged (245 m) | 2016 | **764** |
| optimistic NeuRD η=.5 + threshold | 5992 | — (1.4 m final) | 890 | — (118 m final) |
| Adam lr 1e-2 + threshold | — (192 m) | 5950 | — (2.9 m) | — (213 m) |

The effects of shared features:
1. NeuRD logits are unbounded at the pure-action infosets of KP3's equilibrium. With shared parameters this growth
   drags every other infoset along (collapse to a pure policy at 333 m) until the NeuRD threshold is added. This is
   the most important single ingredient for R2–R4.
2. Sharing makes the strategic update ill-conditioned (NTK condition number 13–50). The stable lr has to be set by
   λ_max, and the full-width cost rises 2–4× over R1 (426 to 764–2016 iterations).
3. Adam breaks the correspondence between η and the realised logit step and stalls the current iterate (§1).
With threshold and SGD, every representation, the NNUE included, converges in the current iterate to 1e-8 under
full width. No closure is used, no average net, and no Adam.

## 5. Sampling ladder (`sampling-ladder/`)

Tabular, 16M games, B = 1024, ε = .1 for S3/S4, seeds 0 and 1 (worse seed). The S0 column is iterations × 30
terminals, converted for comparison.

| rule | S0 terminals to cur 1 m | S1 avg 1 m / 0.25 m (games) | S2 | S3 (strict) | S4 (strict) |
|---|---|---|---|---|---|
| optimistic Hedge η=1 | 36k | 765k / 4.14M | 1.16M / 8.43M | 4.35M / 14.6M | 3.78M / — |
| MMD η=1, α=.1, γ=.05 | 11k | 959k / 4.00M | 1.09M / 5.37M | **2.31M / 8.52M** | **1.19M / 9.54M** |
| PDCFR+ | 24k | 965k / 4.08M | 1.59M / 9.57M | — / — | 8.69M / — |
| MMD η=.25, α=.1, γ=.01 | — | 3.81M / 8.58M | 4.00M / 10.8M | 4.87M / — | 4.69M / 13.1M |

Terminal histories evaluated per game: S1 5, S2 about 4.3, S3/S4 1. Measured in terminal evaluations to a 1 m
average:
- S1: 4.8M
- S2: 4.9M
- S3 (MMD): 2.3M
- S4 (MMD): 1.2M
- S0 current: about 2–11k

**Sampling costs about three orders of magnitude over exact full-width updates.** Efficiency already collapses
at S1: sampling just the deal (6 outcomes) costs as much as sampling everything. So the loss comes from
stochasticity as such, not from importance weighting. Outcome sampling is the cheapest per terminal evaluated, and
the control variate (S4) halves the games to 1 m but not to 0.25 m.

**Current iterate under sampling.** No constant-step rule takes the sampled current policy below about 3 m.
Final values range 2.6–74 m. The best is S1 MMD η=.25 at 2.6–3.0 m; S3 MMD η=1 sits at 20 m. Single-factor
changes that did not fix it:
- geometric batch growth (×1.01 or ×1.003 per iteration, 4M games): best final current 0.8 m (S1 MMD), 4 m (S3),
  with no sustained 1 m crossing;
- diminishing step η_t = η/(1+t/1000) with the magnet speed scaled alike: S1 reaches a sustained 1 m current only
  at 6.6M games; S2 at 13.4M; S3 not within 16M.

## 6. Nested optimisation removed: strict neural runs (S3, `representation-ladder/S3-*`)

Settings: NeuRD-MMD, η = 1, threshold 8, SGD at lr = η/λ_max; one SGD step per 1024-game batch; no target
logits, no Adam, no exact head closure, no separate average net; 16M games, seeds 0 and 1.

| rep | avg 10 m | avg 1 m | avg 0.2473 m | deploy (Polyak) final | current final | SGD steps to avg 1 m | wall, 16M games |
|---|---|---|---|---|---|---|---|
| R1 | 279k | 2.31M | 5.71M | 0.85–0.91 m | 16–20 m | 2.3k | 24 s |
| R3 (MLP 32) | 1.85M | 6.10M | — (10.6M on seed 0) | 0.76–1.26 m | 18–31 m | 6.0k | 30 s |
| R4 (NNUE) | 622k | 2.86M | 9.41M | 1.14–2.02 m | 24–25 m | 2.8k | 77 s |

For comparison, the K-series K3 with closure: about 3.7–4.7M games, about 319k Adam steps (32 per round), two
networks and an exact head solve, taking hours. The direct logit gradient reaches the same 1 m (realisation-average)
level with about 100× fewer optimiser updates and roughly the same or fewer games. The S3 NNUE matches the tabular
learner in games.

One gap remains. The realisation average is a tabular observer, and the deployable Polyak parameter average of the
NNUE ends at 1.1–2.0 m, without a sustained 1 m crossing.

## 7. Maintenance from a certified equilibrium (`maintenance/`)

Setup: warm start at the LP equilibrium (R1 set exactly; R3 fitted by supervised regression, then switched to
self-play), 2000 iterations, B = 1024.

| run | after 1 it | 10 | 100 | 1000 | median 2nd half |
|---|---|---|---|---|---|
| R1 S0 η=1 / .25 | 6e-8 | 7e-8 | 4e-8 | 4e-8 | 4e-8 |
| R1 S3 η=1 (2 seeds) | 2.4–5.5 m | 4–17 m | 7–19 m | 17–22 m | 12–13 m |
| R1 S3 η=.25 | 0.6–1.4 m | 1.5–6.4 m | 8–9 m | 10–17 m | 15–16 m |
| R3 S0 η=.25 | 22 m (fit error) | 0.85 m | 0.12 m | 4e-8 | 4e-8 |
| R3 S3 η=.25 | 22–24 m | 7–87 m | 4–29 m | 24–32 m | 20–22 m |
| R3 η=1 (S0 and S3) | diverges (NaN): lr was set from the NTK at random init; the fitted net's NTK is larger | | | | |

With exact signals there is no systematic drift: the equilibrium is maintained, and R3 even repairs its own fit
error. Under sampling, the immediate loss scales with η (5.5 m vs 1.4 m). The long-run floor (12–22 m) does not:
the magnet is itself an EMA of noisy iterates and has no restoring force along the weak equilibrium-family
direction. Constant-step fluctuation, not bias, dominates maintenance. Recovery to below 1 m in the current iterate
does not occur under sampling. The lr must also be recomputed when the network changes (R3 η=1).

## 8. Answers

1. **Is the current learner mathematically correct?** Yes. The CFV estimator, IS corrections, centring,
   optimistic predictor, realisation-weighted averaging and BR units all match independent references (A1–A6; bias
   ≤ 4e-17, numeric CFV 7e-11). The failures are not bugs.
2. **Where does its inefficiency originate?** It has two sources:
   - Constant strategic steps on noisy signals. The SNR is 0.58 at equilibrium, which gives a 15–20 m
     current-policy floor and wipes out a certified start within one round (6.4 m at η=1).
   - Target fitting with Adam. Adam has a systematic, autocorrelated projection bias (failing even under full
     width), which forced exact head closure, 32 steps per round and a second fitted average network.
   The second is the avoidable one: a direct SGD logit gradient removes it.
3. **Best minimal KP3 baseline:** NeuRD with a logit threshold plus an MMD magnet (an EMA of parameters), plain SGD,
   lr = η/λ_max(NTK). With full width it converges in the last iterate on every representation (R1 426, R4 764
   iterations to 0.25 m sustained). Its tabular form ties with optimistic Hedge (88–1548 iterations) and PDCFR+
   (812) as the fastest of the six rules compared.
4. **What does sampling cost relative to exact updates?** About 10³× in terminal evaluations. To 1 m: 2–11k
   (S0 current) against 1.2–4.9M (S1–S4 average). Under sampling the current iterate does not converge with
   constant steps; diminishing steps help only with non-strict S1/S2.
5. **What does neural approximation cost relative to tabular?** With the threshold and NTK-scaled SGD:
   - full width: 1.8× (R3, R4) to 4× (R2) more iterations;
   - strict sampling: R4 ≈ R1 in games to the 1 m average (2.4–2.9M vs 1.1–2.3M), R3 about 2.5×.
   Without the threshold, shared representations collapse.
6. **Can exact head closure be eliminated?** Yes. With a direct logit gradient and SGD no closure is needed at any
   rung, the NNUE included. Closure only compensates for the Adam target-fitting bias.
7. **Is stable current-iterate convergence achievable?** Under full width, yes: to 1e-8 for R1–R4, and a warm
   start is kept exactly. Under (0,0) sampling with ≤ 16M games, no: the floor is about 3–30 m with constant
   steps, and diminishing steps did not reach a sustained 1 m at S3. Averaging must therefore stay. A linear Polyak
   parameter average deploys at 0.8–2 m without a second fitting loop. Only the tabular realisation average reaches
   0.25 m.
8. **Simplest scalable architecture the evidence justifies:**
   - one policy network (NNUE is fine);
   - NeuRD loss with logit threshold;
   - magnet-EMA regulariser;
   - plain SGD with the strategic step set through the NTK scale;
   - one step per batch;
   - outcome-sampled trajectories (optionally with control variates);
   - linear Polyak parameter averaging for deployment.
   No target logits, Adam, closure or separate average network. **Recommendation: abandon the
   CFV → OH → target → Adam → closure → average-net pipeline.** As the KP3 regression test, use:
   - (a) S0 NeuRD-MMD on R4: current < 0.25 m within 1000 iterations, about 1 s;
   - (b) S3 NeuRD-MMD on R4 at 4M games: average < 1 m, about 20 s.

## 9. Not run, and why

- Faithful NFSP and R-NaD (v-trace, critic) reproductions, and DREAM/ESCHER: these need value or critic heads,
  which are out of scope (no extra value heads). NeuRD-MMD captures the R-NaD regularisation idea.
- The published curves were not extracted or digitised, and only one abstract was fetched (§3 is from knowledge).
- Neural S4 and neural S1/S2: the tabular ladder already locates the deterioration at S1.
- A deployable average below 1 m for neural sampled runs, by any route other than Polyak. A separate average net
  or decaying steps for the neural current is the next step.
- Seeds: two per sampled arm and one per full-width neural arm. Full-width runs are deterministic apart from the
  R3/R4 initialisation.
- K-series-length certification windows (32 × 524k games) were not used. The gates here are efficiency
  comparisons, not certifications.
- AGENTS.md and CLAUDE.md do not exist in this repository, so none were read.
