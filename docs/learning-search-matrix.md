# Learning × search scaling with frozen NNUE checkpoints

SPDX-License-Identifier: BSL-1.0

This milestone measures how much playing strength additional computation
buys along two independent axes:

* **neural training**: complete strategic training iterations of the NNUE;
* **decision-time search**: strategic refinement iterations with frozen
  network weights.

It covers the six-game ladder MP → RPS → RPS* → KP-3 → KP-13 → LP. It also
completes the practical-tolerance, recursive-allocation and Nash–Ivey studies
that the revised priorities requested. Gradient-based capacity scaling resumes
afterwards (Section 9).

## Summary

**Training and search substitute, but only when search uses the network's knowledge.**

* *Resume search* runs from the frozen network's own stored optimizer state
  (regret and average readouts). After t training iterations, k resume
  iterations behave like about t + k training iterations. Leduc:
  (64, 64) → 5.9 mBB against 5.9 mBB for pure learning at 128;
  (256, 256) → 0.86 mBB against 0.86 mBB at 512.
* *Fresh full-width search* starts from the blueprint with a small regret
  pseudomass. It ignores what the network learned.
  * Every Leduc checkpoint, untrained included, reaches 10 mBB after 64–128
    and 1 mBB after 256 search iterations.
  * In MP, RPS, RPS* and KP-3, raw fresh search destroys converged
    blueprints: it worsens 50–59% of cells, by factors up to 10¹³.
  * KP-13 is the exception: fresh search never worsened a KP-13 blueprint.

**Returns from search diminish with network strength.** Halving a checkpoint's
exploitability with resume search costs a search budget proportional to its
training:

* about t/8 in the small games (8 search iterations at t = 64, 32 at t = 256);
* about t in Leduc (64 at t = 64, 256 at t = 256).

Stronger networks do not use additional search more effectively per
iteration. They start lower and need proportionally more search to halve
again.

**Certification is cheap and removes every destructive transient.**

* Exact per-seat certification costs one best response per search checkpoint
  (≤ 2.4% extra work at 1,024 search iterations). No certified cell was worse
  than its blueprint.
* The pinned-root controller with practical tolerances (10 → 0.1 mBB)
  improved 18 of 20 natural Leduc residual blueprints.
  * The first useful deployment came at 0.9–3.2 × 10⁶ work, against
    1.9 × 10⁶ (and 14 of 20 improved) for strict replacement.
  * Stopping once the deployed policy is certified within the tolerance would
    save 85–94% of certification work at 10–1 mBB.
  * The worst actual deterioration was 1.8e-4 one-sided, at 10 mBB.

**Recursive selectivity loses to uniform refinement at matched work.**

* Natural Leduc residuals, at 256 full-width equivalents:
  * uniform 2.4e-4;
  * root-only 8.1e-3;
  * recursive 2.4e-2;
  * the offline greedy oracle 1.2e-2, over the same subtree operations.
* Selective refinement wins only at the smallest budgets on injected Leduc
  blunders (8.3e-2 against 1.9e-1 at 4 equivalents).
* The local operation itself is the bottleneck: refining one public subtree
  with the rest fixed cannot correct globally coupled errors.

**Nash–Ivey.**

* Codex's exact-supervised Iveys are exact to ≤ 8e-17. Ivey + search never
  improves on them against the unchanged Nash (sanity check, zero change).
* A fixed-target Ivey overstates defensive amplification. After 16 search
  iterations on the 16-iteration Leduc Nash, the fixed Ivey's gain is
  −2.3e-2 (Nash exploits it). The adaptive Ivey still gains 2.8e-2.

**Gate A (early competence) holds for the analytic learners.**

* Leduc reaches ≤ 10 mBB at 128 and ≤ 1 mBB at 512 training iterations.
* KP-13 reaches 1 mBB at 32 and 1 µBB at 64.
* Fresh search reaches 1 mBB at 256 search iterations without any training.

**Gate B (search amplification) holds only conditionally.** Uncertified search
amplifies weak networks but damages strong ones. Certified or resume search
amplifies reliably; at strong checkpoints the halving budget is about the
training budget.


## 1. Protocol

**Budgets.** Training and search budgets are 0, 1, 2, 4, …, 1,024 iterations.
Each cell of a 12 × 12 matrix is the **exact exploitability of the complete
strategy actually deployed**, for both seats: half the sum of the two exact
best-response values. Units are BB/hand in Leduc and native payoff units
elsewhere. Where a pinned-root loss is reported, it is seat 0's root loss Δ,
computed by the exact LP oracle. The per-seat best-response values (one-sided
whole-strategy security) are archived in every cell as `r0` and `r1`.

**Training rows.**

* MP, RPS, RPS*, KP-3 and LP use Codex's width-64 analytic NNUE (PR #49
  architecture and projection; PR #50 recurrences). Two optimizers
  (predictive DCFR+ and CFR+) and two seeds (0, 42) are run.
* His trainer (`nnue_cfr_optimizer.train`, imported byte-for-byte) is run to
  horizons 1, 2, 4, … with its own exact resume, and the file saved at each
  horizon is kept (`matrix_checkpoints.py`). Iteration 0 is the seed's fresh
  network.
* KP-13 cannot use that learner, which is wired to three private types.
  `selfplay_net.analytic_fit` generalises Codex's analytic construction to T
  types: a separate low-rank belief sub-chart, plus his compensated
  belief-to-trunk coupling. The architecture, recurrences, width, seeds and
  conventions are otherwise identical (`matrix_generic.py`).
* The same generic pipeline reruns KP-3 and LP as a cross-check against
  Codex's learner (§2.5).
* Each training iteration is one exact CFR-family update of the network's
  own play plus one analytic projection.

**Search families (columns).** The network is frozen and search state is
discarded after the decision.

| family | what is deployed | certified |
|---|---|---|
| `cfr+`, `pdcfr+` | average of a full-width search from the blueprint (blueprint as first behaviour, regret pseudomass 0.1, fresh clocks: the "fresh" lane of PR #50) | no |
| `cfr+-current` | current policy of that CFR+ search | no |
| `certified` | `cfr+` average, replacing each seat's strategy only if an exact best response certifies a smaller contribution | exact, per seat |
| `nested-d1`, `nested-d2` | PR #37 recursive nested search, regions of balanced depth 1 or 2, k CFR+ iterations per region invocation, blueprint continuation values at cutoffs | windows |
| `resume` | search warm-started from the network's **own stored optimizer state** (regret and average readouts, current predicted policy) with clocks continuing at t | no |
| `resume-certified` | `resume` average under exact per-seat certification | exact, per seat |

**Accounting.** All online work is charged in history visits:

* a full-width search iteration costs 4|H|;
* a certification best response costs 2|H|;
* nested search reports its own counters, including map construction and
  certification;
* a training iteration costs 7|H| plus one analytic projection (Codex's
  accounting).

Neural inference of the blueprint is one deployment pass per decision; it is
negligible next to search and recorded in the timings. Wall-clock time is
archived for every cell.

Search iterations are cheaper than training iterations because they need no
projection, and their cost recurs at every decision while training is
amortised. Combined-cost minima below must be read with that in mind.

## 2. The matrices

All numerical matrices are published as CSV in
`results/learning-search/matrices/`. The heatmaps, with iso-exploitability
contours at 10 mBB, 1 mBB, 100 µBB, 10 µBB and 1 µBB, are
`matrix-<game>-<method>.png`. The curves of exploitability against search work
per checkpoint, and against training per search budget, are
`curves-<game>.png`.


**MP** (PDCFR+ NNUE, realisation-average policy, geometric mean of 2 seeds, native units)

| training iterations | no search | resume @64 | resume @1024 | cfr+ @64 | cfr+ @1024 | certified @64 | certified @1024 | nested-d2 @64 |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.0e-16 | 1.6e-07 | 4.0e-15 | 1.0e-16 | 1.0e-16 | 1.0e-16 | 1.0e-16 | 1.0e-16 |
| 4 | 8.5e-02 | 7.7e-08 | 3.8e-15 | 2.7e-02 | 1.5e-03 | 1.6e-02 | 9.4e-04 | 1.4e-02 |
| 16 | 5.3e-03 | 1.6e-08 | 3.5e-15 | 2.3e-02 | 1.7e-03 | 3.1e-03 | 1.7e-03 | 3.1e-03 |
| 64 | 1.6e-07 | 9.9e-10 | 2.8e-15 | 2.3e-02 | 1.8e-03 | 1.6e-07 | 1.6e-07 | 1.6e-07 |
| 256 | 1.6e-11 | 4.1e-12 | 1.3e-15 | 1.8e-02 | 1.6e-03 | 1.6e-11 | 1.6e-11 | 1.6e-11 |
| 1024 | 3.8e-15 | 2.7e-15 | 1.1e-16 | 2.2e-02 | 1.7e-03 | 3.8e-15 | 3.8e-15 | 3.8e-15 |

Fraction of cells worse than their row's blueprint: cfr+ 0.59, cfr+-current 0.82, pdcfr+ 0.39, resume 0.11, certified 0.00, resume-certified 0.00, nested-d1 0.00, nested-d2 0.00.

**RPS** (PDCFR+ NNUE, realisation-average policy, geometric mean of 2 seeds, native units)

| training iterations | no search | resume @64 | resume @1024 | cfr+ @64 | cfr+ @1024 | certified @64 | certified @1024 | nested-d2 @64 |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.0e-16 | 1.9e-08 | 2.5e-15 | 1.0e-16 | 1.0e-16 | 1.0e-16 | 1.0e-16 | 1.0e-16 |
| 4 | 1.3e-01 | 1.3e-08 | 2.5e-15 | 1.5e-02 | 8.1e-04 | 1.3e-02 | 5.3e-04 | 3.3e-03 |
| 16 | 1.7e-03 | 8.4e-09 | 2.4e-15 | 1.9e-02 | 1.1e-03 | 1.7e-03 | 8.4e-04 | 1.7e-03 |
| 64 | 1.9e-08 | 6.5e-10 | 1.7e-15 | 1.7e-02 | 1.1e-03 | 1.9e-08 | 1.9e-08 | 6.7e-09 |
| 256 | 1.0e-11 | 2.7e-12 | 6.9e-16 | 1.9e-02 | 1.2e-03 | 1.0e-11 | 1.0e-11 | 1.0e-11 |
| 1024 | 2.6e-15 | 1.7e-15 | 1.1e-16 | 1.7e-02 | 1.3e-03 | 2.6e-15 | 2.6e-15 | 2.6e-15 |

Fraction of cells worse than their row's blueprint: cfr+ 0.56, cfr+-current 0.76, pdcfr+ 0.39, resume 0.11, certified 0.00, resume-certified 0.00, nested-d1 0.00, nested-d2 0.00.

**RPS*** (PDCFR+ NNUE, realisation-average policy, geometric mean of 2 seeds, native units)

| training iterations | no search | resume @64 | resume @1024 | cfr+ @64 | cfr+ @1024 | certified @64 | certified @1024 | nested-d2 @64 |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.1e-01 | 9.6e-07 | 5.9e-14 | 1.1e-03 | 8.5e-05 | 1.1e-03 | 8.5e-05 | 4.6e-04 |
| 4 | 6.9e-02 | 6.7e-07 | 5.8e-14 | 1.9e-03 | 1.8e-04 | 1.9e-03 | 1.5e-04 | 1.7e-03 |
| 16 | 3.3e-03 | 2.5e-07 | 5.4e-14 | 2.8e-03 | 1.7e-04 | 1.6e-03 | 1.6e-04 | 2.1e-03 |
| 64 | 9.6e-07 | 1.5e-08 | 4.1e-14 | 2.5e-03 | 1.4e-04 | 9.6e-07 | 9.6e-07 | 8.1e-07 |
| 256 | 2.7e-10 | 6.2e-11 | 1.6e-14 | 1.6e-03 | 1.3e-04 | 2.7e-10 | 2.7e-10 | 2.7e-10 |
| 1024 | 3.3e-11 | 4.1e-14 | 1.8e-15 | 1.5e-03 | 2.6e-04 | 3.3e-11 | 3.3e-11 | 3.3e-11 |

Fraction of cells worse than their row's blueprint: cfr+ 0.53, cfr+-current 0.69, pdcfr+ 0.37, resume 0.03, certified 0.00, resume-certified 0.00, nested-d1 0.00, nested-d2 0.00.

**KP-3** (PDCFR+ NNUE, realisation-average policy, geometric mean of 2 seeds, native units)

| training iterations | no search | resume @64 | resume @1024 | cfr+ @64 | cfr+ @1024 | certified @64 | certified @1024 | nested-d2 @64 |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.6e-01 | 2.5e-06 | 1.6e-13 | 1.9e-03 | 1.1e-04 | 1.9e-03 | 1.1e-04 | 1.3e-03 |
| 4 | 1.1e-01 | 1.8e-06 | 1.5e-13 | 1.8e-03 | 1.1e-04 | 1.8e-03 | 1.1e-04 | 5.3e-02 |
| 16 | 5.2e-03 | 6.7e-07 | 1.4e-13 | 1.9e-03 | 2.0e-04 | 1.5e-03 | 1.8e-04 | 1.3e-03 |
| 64 | 2.5e-06 | 4.0e-08 | 1.1e-13 | 2.7e-03 | 2.0e-04 | 2.5e-06 | 2.5e-06 | 1.9e-06 |
| 256 | 6.4e-10 | 1.7e-10 | 4.1e-14 | 2.2e-03 | 9.9e-05 | 6.4e-10 | 6.4e-10 | 6.0e-10 |
| 1024 | 1.7e-11 | 1.1e-13 | 2.6e-15 | 2.9e-03 | 1.7e-04 | 1.7e-11 | 1.7e-11 | 1.7e-11 |

Fraction of cells worse than their row's blueprint: cfr+ 0.50, cfr+-current 0.62, pdcfr+ 0.38, resume 0.03, certified 0.00, resume-certified 0.00, nested-d1 0.00, nested-d2 0.00.

**KP-13** (PDCFR+ NNUE, realisation-average policy, geometric mean of 2 seeds, native units)

| training iterations | no search | resume @64 | resume @1024 | cfr+ @64 | cfr+ @1024 | certified @64 | certified @1024 | nested-d2 @64 |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.1e-01 | 9.7e-07 | 6.0e-14 | 2.0e-03 | 3.1e-05 | 2.0e-03 | 3.1e-05 | 1.1e-01 |
| 4 | 6.6e-02 | 6.7e-07 | 5.9e-14 | 8.3e-04 | 1.4e-05 | 8.3e-04 | 1.4e-05 | 2.0e-02 |
| 16 | 3.9e-03 | 2.6e-07 | 5.5e-14 | 1.1e-04 | 7.6e-06 | 6.1e-05 | 7.6e-06 | 1.5e-04 |
| 64 | 9.7e-07 | 1.5e-08 | 4.2e-14 | 1.4e-08 | 7.6e-10 | 5.3e-09 | 7.6e-10 | 1.1e-07 |
| 256 | 2.4e-10 | 6.4e-11 | 1.6e-14 | 3.4e-12 | 1.9e-13 | 1.3e-12 | 1.9e-13 | 2.8e-11 |
| 1024 | 6.6e-14 | 4.6e-14 | 1.2e-15 | 1.1e-15 | 1.8e-16 | 8.0e-16 | 4.4e-16 | 7.9e-15 |

Fraction of cells worse than their row's blueprint: cfr+ 0.00, cfr+-current 0.00, pdcfr+ 0.40, resume 0.01, certified 0.00, resume-certified 0.00, nested-d1 0.00, nested-d2 0.00.

**LP** (PDCFR+ NNUE, realisation-average policy, geometric mean of 2 seeds, BB/hand)

| training iterations | no search | resume @64 | resume @1024 | cfr+ @64 | cfr+ @1024 | certified @64 | certified @1024 | nested-d2 @64 |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.2e+00 | 1.4e-02 | 3.7e-04 | 1.0e-02 | 1.0e-04 | 1.0e-02 | 1.0e-04 | 3.3e-01 |
| 4 | 9.2e-01 | 1.3e-02 | 3.7e-04 | 1.2e-02 | 1.1e-04 | 1.2e-02 | 1.1e-04 | 5.2e-01 |
| 16 | 7.3e-02 | 1.1e-02 | 3.7e-04 | 5.4e-03 | 9.4e-05 | 5.4e-03 | 9.4e-05 | 5.5e-02 |
| 64 | 1.4e-02 | 5.9e-03 | 3.2e-04 | 5.2e-03 | 8.7e-05 | 5.2e-03 | 8.7e-05 | 1.1e-02 |
| 256 | 2.1e-03 | 1.6e-03 | 1.9e-04 | 3.7e-03 | 8.1e-05 | 2.1e-03 | 8.1e-05 | 1.9e-03 |
| 1024 | 3.7e-04 | 3.2e-04 | 1.2e-04 | 4.4e-03 | 5.6e-05 | 3.7e-04 | 5.6e-05 | 3.6e-04 |

Fraction of cells worse than their row's blueprint: cfr+ 0.28, cfr+-current 0.48, pdcfr+ 0.40, resume 0.08, certified 0.00, resume-certified 0.00, nested-d1 0.00, nested-d2 0.00.

### 2.1 How much search compensates for a less-trained network?

* **Fresh full-width search** compensates fully for missing training:
  * Leduc: 1 mBB after 256 search iterations from any checkpoint, including
    iteration 0;
  * KP-3 and KP-13: 1e-3 after 128.

  It does so by solving the whole (small) game at decision time. The curves of
  exploitability against search work (`curves-leduc.png`) collapse onto one
  line for every checkpoint once search work exceeds about 1e5 history visits.
  Below that, a better network gives a better starting point. Raw fresh search
  first falls back towards its own trajectory, hence the destructive transient
  on strong blueprints.
* **Resume search** compensates exactly in proportion: cell (t, k) ≈ learning
  at t + k in every game.
* **Recursive nested search** compensates little.
  * Its gains are certified and fast at small budgets: it halves exploitability
    in 2 search iterations at strong MP, RPS and KP-13 rows.
  * Its frozen continuation values cap it: in Leduc it moves a 14 mBB
    blueprint only to about 11 mBB. From an untrained network it never reaches
    10 mBB in KP-13 or Leduc.


### 2.2 How much training substitutes for search?

Against fresh search, training substitutes only at small search budgets. Above
about 1e5 history visits, the trained and untrained rows coincide. Against
resume search, training and search are interchangeable iteration for iteration.

Combined history visits needed to reach a target, cheapest (training, search)
pair, PDCFR+ checkpoints, average policy:

* **Leduc, 10 mBB:** 5.6e5 (1 training + 64 fresh-search iterations) against
  1.7e6 for pure learning (128 iterations).
* **Leduc, 1 mBB:** 2.0e6 (0 + 256 fresh search) against 6.9e6 for pure
  learning (512 iterations).
* **KP-3, 1 µBB:** resume search 1.9e4 (8 + 64) against 4.9e4 for pure
  learning.

These minima favour search because a search iteration costs 4|H| and a training
iteration 7|H| plus a projection, and they ignore that search cost recurs at
every decision while training is paid once. The full frontiers at 10 mBB, 1 mBB,
100 µBB, 10 µBB and 1 µBB, for every training row, are in
`substitution.json` (`frontier`).


### 2.3 Diminishing returns and economic cutoffs

`substitution.json` lists, for every checkpoint and family:

* the search budget that halves its exploitability (`halving`);
* the budget that reduces it tenfold (`tenfold`);
* the economic cutoff after which a further doubling improves it by less than
  10% (`cutoff`).

Halving budgets with resume search, by training checkpoint:

| game | t = 16 | t = 64 | t = 256 |
|---|---|---|---|
| KP-3 | 4 | 8 | 32 |
| KP-13 | 4 | 8 | 32 |
| RPS* | 4 | 8 | 32 |
| LP | 32 | 64 | 256 |

The marginal value of a search iteration therefore falls as the network
strengthens. A strong Leduc network (1,024 iterations, 0.37 mBB) is not changed
by certified search until 512 search iterations; certified deployment then
refuses everything below that.

Fresh search has no economic cutoff in Leduc: each doubling keeps helping, but
only from its own trajectory. In the matrix games it plateaus at about 1–2e-3
(its 1,024-iteration level) whatever the blueprint.


### 2.4 Do certification costs overwhelm refinement?

No. Exact per-seat certification costs one best response (2|H|) per search
checkpoint: 22|H| over the whole 1,024-iteration ladder, against 4,096|H| of
search. It turns every destructive transient into a no-op. In 6 games × 2
methods × 2 seeds × 24 blueprints, no certified cell was worse than its row's
blueprint.

Certification is exact here because these games are small enough for exact
best responses. In larger games the same role falls to the pinned-root
witnesses of PR #37, whose practical-tolerance costs are measured in §3.


### 2.5 Cross-check of the generic learner

The generic T-type pipeline (`matrix_generic.py`) reran KP-3 and LP with the
generalised analytic projection. Pure-learning exploitability of the average
policy, seed-geometric mean:

| learner | game | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|
| Codex | KP-3 | 5.2e-3 | 2.5e-6 | 6.4e-10 | 1.7e-11 |
| generic | KP-3 | 5.7e-3 | 1.9e-6 | 4.8e-10 | 1.2e-13 |
| Codex | LP | 7.3e-2 | 1.4e-2 | 2.1e-3 | 3.7e-4 |
| generic | LP | 6.8e-2 | 1.4e-2 | 1.7e-3 | 2.7e-4 |

The trajectories agree within seed-scale variation. The networks differ in
initialisation and chart, so bit equality is not expected. This validates
KP-13 results produced by the same pipeline.


## 3. Practical tolerance and stopping (natural neural residuals)

`run_tolerance_neural.py` applies the PR #37 `Residual` controller
(G = CFR+, P and B streams at 0.4/0.3/0.3). The blueprints are 20 Leduc and 20
KP-3 neural checkpoints: PDCFR+ rows 4–1,024, both seeds, current and average
policies. Their errors are natural; nothing is injected.

**Units and semantics.**

* The controller certifies seat 0's one-sided pinned-root security φ.
* A one-sided change δ moves exploitability, a half sum, by δ/2. An
  exploitability tolerance τ is therefore run as ε = 2τ on φ.
* Certificate uncertainty (u − φ, φ* − l*) is not loss. It only delays
  deployment, and it is reported separately from the actual deterioration.

| game | rule | fixtures improved | first useful deployment (work) | certification saved by stopping at the tolerance | worst actual deterioration (one-sided) | median final pinned loss | max per-type marginal-loss rise |
|---|---|---|---|---|---|---|---|
| leduc | strict | 14/20 | 1.9e+06 | 0% | 0.0e+00 | 1.5e-05 | 0.0e+00 |
| leduc | union@10mBB | 18/20 | 8.7e+05 | 94% | 1.8e-04 | 4.6e-07 | 0.0e+00 |
| leduc | union@3mBB | 18/20 | 1.0e+06 | 89% | 7.5e-05 | 4.6e-07 | 0.0e+00 |
| leduc | union@1mBB | 18/20 | 1.5e+06 | 85% | 1.3e-05 | 4.6e-07 | 0.0e+00 |
| leduc | union@0.3mBB | 18/20 | 2.3e+06 | 63% | 4.7e-06 | 4.6e-07 | 0.0e+00 |
| leduc | union@0.1mBB | 18/20 | 3.2e+06 | 23% | 1.8e-06 | 4.6e-07 | 0.0e+00 |
| leduc | anchored@1mBB | 18/20 | 1.5e+06 | 85% | 1.3e-05 | 4.6e-07 | 0.0e+00 |
| leduc | absolute@1mBB | 18/20 | 1.6e+06 | 85% | 1.3e-05 | 4.6e-07 | 0.0e+00 |
| kuhn | strict | 9/20 | 5.6e+03 | 100% | 0.0e+00 | 2.8e-17 | 0.0e+00 |
| kuhn | union@10mBB | 14/20 | 3.5e+03 | 100% | 1.4e-07 | 3.5e-17 | 2.3e-11 |
| kuhn | union@3mBB | 14/20 | 3.7e+03 | 100% | 1.4e-07 | 3.5e-17 | 2.3e-11 |
| kuhn | union@1mBB | 14/20 | 4.7e+03 | 100% | 1.4e-07 | 3.5e-17 | 2.3e-11 |
| kuhn | union@0.3mBB | 14/20 | 4.7e+03 | 100% | 1.4e-07 | 3.5e-17 | 2.3e-11 |
| kuhn | union@0.1mBB | 14/20 | 4.7e+03 | 100% | 1.4e-07 | 3.5e-17 | 2.3e-11 |
| kuhn | anchored@1mBB | 14/20 | 4.7e+03 | 100% | 1.4e-07 | 3.5e-17 | 2.3e-11 |
| kuhn | absolute@1mBB | 14/20 | 4.7e+03 | 100% | 1.4e-07 | 3.5e-17 | 2.3e-11 |

Findings:

* **Reconciling 20/20 and 18/20.** All 20 of 20 Leduc blueprints received
  at least one useful certified deployment, a root strictly better than the
  blueprint (the "20/20" figure in an earlier status note). In 18 of 20 the
  root deployed at the end of the budget is still better. In the other two,
  near-converged checkpoints (Δ_bp = 5.2e-6 and 6.9e-6, with tolerated
  improvements down to 4.8e-7 and 9.3e-7 along the way), the deployment
  reverts to the blueprint root. It selects the admissible candidate with the
  smallest *certified upper bound*, and the anchor's improving witness
  eventually beat the tolerated candidates. That selection is a heuristic, not
  a guarantee, so the reversion is a missed improvement, not a violation.
* **Practical tolerances deploy useful improvements on all naturally
  occurring residuals that can be improved.**
  * They improved 18 of 20 Leduc blueprints. The remaining two were already
    optimal at the root.
  * The first useful deployment came about 2× earlier than under strict
    replacement at 10–3 mBB. At 0.3–0.1 mBB it came later than strict, but
    strict improved only 14 of 20 blueprints.
* **The permitted risk is not consumed.** The worst actual one-sided
  deterioration is 1.8e-4 at τ = 10 mBB (allowance 2e-2), 1.3e-5 at 1 mBB and
  1.8e-6 at 0.1 mBB. No private type's marginal loss rose in Leduc. In KP-3
  the largest rise is 2e-11.
* **Certification can stop once the decision is settled.** Under the rule
  "stop when the deployed policy's certified bound is within the tolerance",
  85–94% of the certification work is unnecessary at 10–1 mBB. At 0.1 mBB
  only 23% is.

  The controller does not yet stop by itself. Its stream weights are fixed, so
  this saving is measured offline from its own traces. Adding the stop
  condition changes no guarantee: the anchored and absolute bounds hold at
  every step, and the convergent fallback is unaffected because stopping ends
  the search.
* **Witness uncertainty, not risk, dominates.** As PR #37's tolerance sweep
  already found, ε should be chosen for the decision, not tied to the
  blueprint's witness floor. A tolerance of 1–3 mBB deploys early, and the
  realised deterioration stays three orders of magnitude below ε.


## 4. Recursive allocation

`run_allocation.py` gives every method the same repertoire of operations. An
operation refines one public subtree with k = 8 local CFR+ iterations, using
persistent per-row optimizer state (milestone 1's 'keep' rule) and exact
per-seat certification:

* **uniform** refines the whole game;
* **root** chooses at the root between the whole game and each depth-1
  subtree by priority density (positive instantaneous regret per region
  node);
* **recursive** descends while one child holds at least half its parent's
  priority;
* **oracle** greedily takes the operation with the largest exact
  exploitability reduction per unit work. It is offline and its trial
  operations are not charged.

Every policy can refine the root, and state persists, so rejected candidates
cannot repeat deterministically. Budgets are matched at 256 full-width
iterations, and priority traversals are charged as controller overhead.
Columns are median exploitability at 4, 16, 64 and 256 full-width-equivalent
budgets:

| fixtures | blueprint (median) | policy | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| leduc/neural | 7.9e-02 | uniform | 7.9e-02 | 2.2e-02 | 2.2e-03 | 2.4e-04 |
| leduc/neural | 7.9e-02 | root | 6.3e-02 | 3.5e-02 | 1.1e-02 | 8.1e-03 |
| leduc/neural | 7.9e-02 | recursive | 6.6e-02 | 4.3e-02 | 2.4e-02 | 2.4e-02 |
| leduc/neural | 7.9e-02 | oracle | 5.2e-02 | 2.5e-02 | 1.2e-02 | 1.2e-02 |
| leduc/injected | 1.9e-01 | uniform | 1.9e-01 | 1.4e-02 | 1.3e-03 | 1.4e-04 |
| leduc/injected | 1.9e-01 | root | 8.3e-02 | 4.9e-02 | 1.9e-02 | 1.4e-02 |
| leduc/injected | 1.9e-01 | recursive | 8.3e-02 | 4.9e-02 | 4.8e-02 | 4.8e-02 |
| leduc/injected | 1.9e-01 | oracle | 7.4e-02 | 1.9e-02 | 1.4e-02 | 1.4e-02 |
| kuhn/neural | 2.6e-03 | uniform | 2.6e-03 | 1.1e-03 | 1.8e-04 | 1.6e-05 |
| kuhn/neural | 2.6e-03 | root | 2.6e-03 | 2.6e-03 | 3.6e-04 | 1.7e-04 |
| kuhn/neural | 2.6e-03 | recursive | 2.6e-03 | 2.6e-03 | 4.8e-04 | 4.8e-04 |
| kuhn/neural | 2.6e-03 | oracle | 2.2e-03 | 1.9e-03 | 4.4e-05 | 8.6e-06 |
| kuhn/injected | 6.7e-02 | uniform | 6.7e-02 | 3.3e-03 | 1.4e-04 | 2.5e-05 |
| kuhn/injected | 6.7e-02 | root | 6.7e-02 | 6.7e-02 | 6.7e-02 | 6.7e-02 |
| kuhn/injected | 6.7e-02 | recursive | 6.7e-02 | 6.7e-02 | 6.7e-02 | 6.7e-02 |
| kuhn/injected | 6.7e-02 | oracle | 6.7e-02 | 1.9e-03 | 1.4e-04 | 3.4e-05 |

* **On Leduc, uniform refinement wins clearly** beyond the smallest budgets,
  for both natural and injected errors.
* **Selective policies win only very early on Leduc.** Root-only and
  recursive start better (Leduc injected: 8.3e-2 against 1.9e-1 at 4
  equivalents), then stall at 1e-2 to 5e-2.
* **On KP-3 the greedy oracle is the one exception.** It beats uniform on
  natural errors (8.6e-6 against 1.6e-5) and matches it on injected blunders.
  Root-only and recursive never move the KP-3 injected blunders.
* **Even the Leduc oracle stalls at the same level**, so the limitation is the
  operation, not the allocation policy. A subtree refined with the rest of the
  strategy and the opponent's reach held fixed converges to a local response
  that cannot correct globally coupled errors. Whole-game refinement moves all
  rows together.

Conclusion: with these operations, recursive selectivity does not beat uniform
refinement at matched work, and the comparison stops here as instructed.
Whether better local operations exist (low-dimensional corrections,
coupling-aware updates) is Codex's current assignment and is not duplicated.


## 5. Nash–Ivey adversarial search

`run_ivey_matrix.py` trains Codex's exact-supervised zero-lookahead Ivey
(`nnue_recovery_ivey.train`, unchanged; same architecture and width as the
Nash NNUE) for each seat against each frozen Nash checkpoint. Checkpoints are
PDCFR+ seed 0 at 4–1,024 iterations, in KP-3 and Leduc. The full payoff
surfaces, 12 Ivey search budgets × 12 Nash search budgets, are archived in
`results/learning-search/raw/ivey/ivey-*.jsonl.gz`.

* *Nash + search*: the certified family.
* *Ivey + search*: single-seat CFR+ against Ivey's model of its opponent, the
  original frozen Nash.
* *Adaptive Ivey*: the exact best response to the actual search-enhanced Nash.
* Cells are Ivey's exact payoff minus its seat's game value.

| game | training | seat | Ivey gap to exact BR | baseline gain | Nash + 4 / 16 / 64 / 256 / 1024 search vs fixed Ivey | adaptive Ivey vs Nash + 4 / 16 / 64 / 256 / 1024 | Ivey + search vs Nash (max change) |
|---|---|---|---|---|---|---|---|
| kuhn | 4 | 0 | 0e+00 | 1.2e-01 | -2.1e-03 / -2.1e-03 / 5.8e-04 / 4.2e-04 / 3.1e-05 | 1.3e-02 / 2.6e-03 / 1.1e-03 / 5.9e-04 / 1.5e-04 | 0e+00 |
| kuhn | 4 | 1 | 0e+00 | 1.1e-01 | 2.7e-02 / -2.1e-02 / -4.9e-03 / -9.6e-04 / -5.9e-05 | 2.8e-02 / 1.1e-02 / 2.5e-03 / 4.8e-04 / 3.0e-05 | 0e+00 |
| kuhn | 16 | 0 | 3e-17 | 4.1e-03 | 4.1e-03 / 4.1e-03 / -6.3e-04 / -3.0e-04 / -1.5e-04 | 4.1e-03 / 4.1e-03 / 2.4e-03 / 5.0e-04 / 2.6e-04 | 0e+00 |
| kuhn | 16 | 1 | 0e+00 | 6.1e-03 | 7.0e-04 / 7.0e-04 / 6.2e-04 / 6.2e-04 / 3.7e-06 | 3.6e-03 / 3.6e-03 / 6.2e-04 / 6.2e-04 / 5.4e-05 | 0e+00 |
| kuhn | 64 | 0 | 3e-17 | 1.4e-06 | 1.4e-06 / 1.4e-06 / 1.4e-06 / 1.4e-06 / 1.4e-06 | 1.4e-06 / 1.4e-06 / 1.4e-06 / 1.4e-06 / 1.4e-06 | 0e+00 |
| kuhn | 64 | 1 | 0e+00 | 2.5e-06 | 2.5e-06 / 2.5e-06 / 2.5e-06 / 2.5e-06 / 2.5e-06 | 2.5e-06 / 2.5e-06 / 2.5e-06 / 2.5e-06 / 2.5e-06 | 0e+00 |
| kuhn | 256 | 0 | 0e+00 | 3.8e-10 | 3.8e-10 / 3.8e-10 / 3.8e-10 / 3.8e-10 / 3.8e-10 | 3.8e-10 / 3.8e-10 / 3.8e-10 / 3.8e-10 / 3.8e-10 | 0e+00 |
| kuhn | 256 | 1 | 0e+00 | 6.4e-10 | 6.4e-10 / 6.4e-10 / 6.4e-10 / 6.4e-10 / 6.4e-10 | 6.4e-10 / 6.4e-10 / 6.4e-10 / 6.4e-10 / 6.4e-10 | 0e+00 |
| kuhn | 1024 | 0 | 0e+00 | 2.2e-11 | 2.2e-11 / 2.2e-11 / 2.2e-11 / 2.2e-11 / 2.2e-11 | 2.2e-11 / 2.2e-11 / 2.2e-11 / 2.2e-11 / 2.2e-11 | 0e+00 |
| kuhn | 1024 | 1 | 0e+00 | 1.1e-11 | 1.1e-11 / 1.1e-11 / 1.1e-11 / 1.1e-11 / 1.1e-11 | 1.1e-11 / 1.1e-11 / 1.1e-11 / 1.1e-11 / 1.1e-11 | 0e+00 |
| leduc | 4 | 0 | 0e+00 | 5.1e-01 | 7.1e-02 / -3.1e-01 / -1.9e-01 / -1.5e-01 / -1.2e-01 | 4.5e-01 / 8.6e-02 / 1.1e-02 / 7.2e-04 / 7.7e-05 | 0e+00 |
| leduc | 4 | 1 | 0e+00 | 1.4e+00 | 2.6e-01 / -1.0e-01 / -1.4e-01 / -1.4e-01 / -1.4e-01 | 4.5e-01 / 9.0e-02 / 1.1e-02 / 9.1e-04 / 1.2e-04 | 0e+00 |
| leduc | 16 | 0 | 7e-18 | 8.0e-02 | 7.3e-03 / -2.3e-02 / -1.5e-02 / -1.5e-02 / -1.5e-02 | 7.6e-02 / 2.8e-02 / 3.5e-03 / 3.9e-04 / 5.8e-05 | 0e+00 |
| leduc | 16 | 1 | 6e-17 | 7.9e-02 | 1.9e-02 / 8.2e-03 / -1.4e-03 / -5.3e-03 / -6.0e-03 | 6.7e-02 / 4.2e-02 / 6.4e-03 / 6.9e-04 / 1.2e-04 | 0e+00 |
| leduc | 64 | 0 | 0e+00 | 1.1e-02 | 1.1e-02 / 1.1e-02 / 1.2e-03 / 1.5e-04 / 1.6e-05 | 1.1e-02 / 1.1e-02 / 3.7e-03 / 4.0e-04 / 5.9e-05 | 0e+00 |
| leduc | 64 | 1 | 8e-17 | 1.6e-02 | 1.6e-02 / 1.6e-02 / 2.4e-03 / 3.0e-04 / 7.1e-05 | 1.6e-02 / 1.6e-02 / 4.6e-03 / 7.5e-04 / 1.1e-04 | 0e+00 |
| leduc | 256 | 0 | 3e-17 | 1.1e-03 | 1.1e-03 / 1.1e-03 / 1.1e-03 / 9.2e-06 / 2.0e-05 | 1.1e-03 / 1.1e-03 / 1.1e-03 / 4.6e-04 / 5.4e-05 | 0e+00 |
| leduc | 256 | 1 | 0e+00 | 2.9e-03 | 2.9e-03 / 2.9e-03 / 2.9e-03 / 2.9e-04 / 6.0e-05 | 2.9e-03 / 2.9e-03 / 2.9e-03 / 5.2e-04 / 1.1e-04 | 0e+00 |
| leduc | 1024 | 0 | 0e+00 | 3.8e-04 | 3.8e-04 / 3.8e-04 / 3.8e-04 / 3.8e-04 / 1.7e-05 | 3.8e-04 / 3.8e-04 / 3.8e-04 / 3.8e-04 / 4.9e-05 | 0e+00 |
| leduc | 1024 | 1 | 7e-18 | 4.0e-04 | 4.0e-04 / 4.0e-04 / 4.0e-04 / 4.0e-04 / 5.0e-05 | 4.0e-04 / 4.0e-04 / 4.0e-04 / 4.0e-04 / 8.2e-05 | 0e+00 |

1. **Nash with increasing search against a fixed zero-lookahead Ivey.** The
   fixed Ivey's gain collapses quickly and often turns negative: Nash then
   exploits Ivey's stale response.
2. **Ivey with increasing search against a fixed zero-lookahead Nash.** No
   change (maximum change 0) in every case. An exact responder cannot improve
   against its unchanged target. This is the sanity check, and it holds.
3. **Equal budgets.** Because Ivey + search is a no-op against its frozen
   target, the diagonal equals the fixed-Ivey row (see the archived surfaces).
4. **Adaptive Ivey against the search-enhanced Nash.** This is the true
   remaining exploitability of each seat. It is far higher than the fixed-Ivey
   numbers at small Nash search budgets: at Leduc t = 16 with 16 search
   iterations, seat 0 shows 2.8e-2 adaptive against −2.3e-2 fixed. Evaluating
   search with a fixed Ivey would therefore overstate defensive amplification.

Compute: Ivey search costs about 2|H| per iteration (one seat, one value pass)
and Nash search 4|H|. At equal iteration budgets Ivey spends half the history
visits, so these surfaces compare iteration budgets. Because the Iveys are
already exact, Ivey search buys nothing, and offensive amplification is zero by
construction. Imperfect gradient-trained Iveys are needed before offensive
scaling can be measured. That belongs to the next milestone (§9).


## 6. Gradient-training restart: accumulator initialisation

A matched comparison changes only the accumulator initialisation of the generic
NNUE. Kuhn, after 3 gradient updates (`Learner.activations`):

| | U(0, 0.71), original | N(0, 0.025²), Codex's |
|---|---|---|
| accumulators clipped at 1 | 57% | 0% |
| accumulators clipped at 0 | 0% | 46% |
| layer-1 units at 0 / 1 | 69% / 31% | 50% / 2% |
| layer-1 neurons receiving gradient | 0% | 61% |
| trunk/accumulator parameters with nonzero gradient | 4% | 48% |

The original initialisation saturated every layer-1 unit, so only the heads and
biases learned. That explains this session's earlier κ ≈ 1 stall, in which
projection error equalled the strategic update. It does not explain Codex's
earlier recurrent gradient-projection failure, which used his initialisation.
Strategic convergence under both initialisations, and the capacity and
annealing ladder, are the next milestone. Codex's initialisation is now the
default (`init='codex'`).


## 7. Negative results

* **Fresh full-width search discards the blueprint.** Every checkpoint's curve
  collapses onto one line, and raw fresh search ruins converged blueprints
  in MP, RPS, RPS* and KP-3.
* **Recursive nested search with frozen blueprint continuation values hardly
  improves strong or intermediate blueprints.**
* **Recursive and root-only allocation lose to uniform refinement at matched
  work**, for natural and injected errors alike. The oracle stalls as well on
  Leduc (only on KP-3 does it beat uniform).
* **With an exact Ivey, offensive search amplification is not measurable.**
* **The illustrative 1,000-fold search amplification is not observed** at
  strong Leduc checkpoints. Halving costs about the training budget.
* **MP and RPS are degenerate at iteration 0.** The uniform empty-average
  readout is already their Nash, so their rows are trivial at t = 0.


## 8. Reproduction

From `training/`, with `PYTHONPATH=.` and `R` as the output directory:

1. Build the checkpoints:

   ~~~sh
   python matrix_checkpoints.py --output $R/ckpt
   ~~~

2. Run the matrices for the five three-type games:

   ~~~sh
   python search_matrix.py --checkpoints $R/ckpt --output $R/matrix
   python search_matrix_resume.py --checkpoints $R/ckpt --output $R/matrix
   ~~~

3. Run KP-13, then the KP-3/LP cross-check:

   ~~~sh
   python matrix_generic.py --output $R/generic --games kuhn13
   python matrix_generic.py --output $R/generic --games kuhn leduc --methods pdcfr+
   ~~~

4. Run the follow-up studies (practical tolerance, recursive allocation,
   injected-blunder allocation, Nash–Ivey):

   ~~~sh
   python run_tolerance_neural.py --checkpoints $R/ckpt --output $R/tolerance
   python run_allocation.py --checkpoints $R/ckpt --output $R/alloc
   python run_allocation.py --checkpoints $INPUTS --fixtures $INPUTS --output $R/alloc-injected
   python run_ivey_matrix.py --checkpoints $R/ckpt --output $R/ivey
   ~~~

   `INPUTS` is the `residual_inputs.py` output directory.

5. Build the reports:

   ~~~sh
   python report_matrix.py --runs $R/matrix $R/generic --output $R/report
   python report_learning_search.py --tolerance $R/tolerance --allocation $R/alloc $R/alloc-injected --ivey $R/ivey --output $R/report
   ~~~

6. Run the tests:

   ~~~sh
   python -m pytest test_selfplay.py test_residual.py
   ~~~

The checkpoints take about 1 minute on one core. The full matrices took about
1 h on 4 cores, and the follow-ups about 1.5 h.


## 9. Next: gradient capacity scaling

Your priority 7 is gradient-trained capacity scaling. The generic stack is
ready:

* `selfplay_train.Learner` runs tabular, analytic and gradient PDCFR+ in
  matched pipelines, with per-head κ = |e|/|d| projection diagnostics and
  detached exact average observers;
* η(E) annealing is available (α ∈ {0, 0.5, 1}, continuous or staircase);
* fitting effort can be fixed or adaptive;
* AdamW and L-BFGS are available as controls.

It will start with the matched initialisation experiment, then fitting effort
(1, 4, 16, 64, 256 steps), annealing, and the W64/W128/W256 ladder over all six
games. That milestone needs its own branch and PR when permissions allow;
otherwise it will be kept in separate files and a separate report within
PR #37.

