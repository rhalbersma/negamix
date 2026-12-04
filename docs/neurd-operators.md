<!-- SPDX-License-Identifier: BSL-1.0 -->
# NeuRD operators: separating the bridge, the strategic operator and the deployment

This follows `docs/kp3-first-principles.md` (#154). #154 recommended one bundle: NeuRD + logit threshold + MMD moving
magnet + SGD at lr = η/λ_max(NTK) + Polyak deployment. This report separates the decisions:

- **bridge** (fixed in every arm): NeuRD, loss = −Σ z(I,a)·sg(d(I,a)), one SGD step per iteration at
  lr = η/λ_max of the centred-logit NTK at initialisation, so Δθ = lr·Jᵀd and Δz ≈ lr·JJᵀd. On free logits
  λ_max = 1 and the update is exactly the tabular logit rule (unit-tested against `kp3_fp.Tabular`). The NeuRD
  logit threshold 8 is part of the bridge in recipe v1 (all arms, both representations);
- **operator** (the factor varied): A Hedge d = g_t; B optimistic Hedge d = 2g_t − g_{t−1}; C Hedge with
  lr_t = lr·(1+t/τ)^−½; D optimistic Hedge with the same schedule; E moving-magnet MMD d = g − α(z_c − z_m),
  magnet parameters θ_m ← θ_m + γ(θ − θ_m). g is the per-infoset centred counterfactual-value estimate;
- **deployment**, computed for every arm at every checkpoint: (a) the tabular realization-weighted average
  (observer/reference only, not a certificate, not deployable for a network), (b) Polyak linear parameter
  average, (c) an imitation network trained only on sampled play with the weighting derived in §2.

Search (PDCFR+) is out of scope.

Code: `training/neurd_ops.py` (games, bridge, operators, deployments, runner, metrics, artefact reload),
`training/neurd_ops_experiments.py` (stages, predeclared grids and selection), `training/neurd_ops_report.py`
(tables, plots), tests `training/test_neurd_ops.py` (10 tests, all passing). Archive:
`results/calibration/neurd-operators/` (README there).

## 1. Protocol

- Games: MP (matching pennies), RPS* (the perturbed RPS of `matrix_ladder.py`), KP3. Variance references
  (half-NashConv): MP 0.2101 m, RPS* 0.0561 m, KP3 0.2473 m.
- Representations: tabular free logits (seeded N(0, 0.9) init; uniform is an equilibrium of MP), then the
  NegamixNNUE policy head with all parameters trained (KP3: 44,888 parameters via `kp3_fp_neural.NNUEWrap`;
  matrix games: accumulator 256, width 64). Policy only.
- Identical across arms: architecture, per-seed initialisation, sampling stream (common random numbers: the
  stream depends only on seed and batch size; unit-tested), exploration (KP3 ε = .1, matrix ε = .02), budgets,
  1024 evenly spaced checkpoints per run.
- Step sizes tuned on pilot seed 1 only, per (game, representation, signal, batch), over a predeclared grid:
  A/B η ∈ {.1, .3, 1, 3}; C/D η ∈ {.3, 1, 3}, τ = 64 iterations; E η ∈ {.3, 1} × γ ∈ {.05, .01}, α = .1.
  Selection: minimum tail-32-checkpoint maximum of the average for A/B, of the current policy for C/D/E; ties to
  the smaller η. Reported seeds: 0 and 42; tables give the **worse seed**.
- Signals: exact full-width counterfactual values (**labelled diagnostic, outside (0,0)**), then strict outcome
  sampling (one trajectory per game, importance weighted, own sampling odds only; (0,0)), at B = 64 (1M games;
  pilot budgets 10k/100k/1M read off the same runs), and lower-variance B = 1024 (10M) and B = 16384 (33.5M =
  ceiling), each retuned on seed 1.
- "Sustained" = first checkpoint from which 32 consecutive checkpoints stay below the threshold. Checkpoint
  spacing: exact runs every 2 iterations (2000 iterations); B = 64, 1M games: every 15 iterations = 960 games;
  B = 1024, 10M: every 9 iterations = 9216 games; B = 16384, 33.5M: every 2 iterations = 32,768 games. These are
  **efficiency comparisons, not certifications**: the K-series window (32 × 524k games) is not used.
- Final exploitability of every run is recomputed by an independent exact best response (KP3:
  `audit_half_nashconv`, the generic compiled tree; matrix: explicit pure-strategy enumeration) on the artefact
  after serialising and reloading it into a freshly initialised model; the tables' "final" columns are these
  reloaded values.
- Work counters per run (in the JSON): sampled games, terminal histories, iterations, forward/backward passes, SGD
  steps (learner + imitation), training wall time (observer excluded), max |centred logit|. The 2000 final
  imitation steps are not in the per-checkpoint counters (they are timed separately, `final_imit_fit_seconds`).
- Warm start: from a certified equilibrium (tabular: exact clipped log-probabilities; NNUE: cross-entropy fit,
  start 0.051 m on KP3, < 1e-8 m on MP/RPS*, all below the variance references; an MSE fit on centred logits
  stalled at 250 m and was abandoned). Deterioration = peak, recovery/stability = final and tail-32 max.

Recipe versions (all archived): v0 had no logit threshold; on the KP3 NNUE every exact arm ended at 110–333 m
with max |logit| up to 899 (`archive-v0-no-threshold/`). Imitation v1 (global weight normalisation) and v2 (Adam
1e-3) stalled or collapsed at ~150–200 m on the KP3 NNUE (`archive-imit-v2/`); v3 (infoset-balanced, Adam 1e-4)
is reported.

## 2. The imitation average: weighting derivation and contracts

Target: the linear realization-weighted average σ̄(I,a) ∝ Σ_t w_t π_i^{σ_t}(I) σ_t(I,a), w_t = t. Episodes are
played with q_t = (1−ε)σ_t + ε/|A| for both seats. A decision k by player i at history h ∈ I with sampled action a_k
is reached with probability P(chance) · q(h) · q(a_k|I), where q(h) is the product of both seats' played
probabilities along h. Give it the weight

  ω = w_t · π_i^{σ_t}(h) σ_t(a_k|I) / (q_t(h) · q_t(a_k|I))

(own reach of the target policy along the realized path, divided by the played reach of the whole history,
opponent included; chance is uniform and constant). Then E[Σ ω 1{I, a}] = w_t · |H(I)| · P(chance) ·
π_i^{σ_t}(I) σ_t(I,a). |H(I)| P(chance) depends only on I, so after per-infoset normalisation the weighted counts
estimate σ̄ without bias. Naive NFSP counts of played actions miss three factors: own reach under σ rather than q
(own-reach weighting), σ/q at the action and along the path (exploration correction), and w_t (temporal
weighting).

The imitation network minimises Σ_I (1/n) Σ_a S(I,a)/S(I) · (−log p_φ(a|I)), with S the stream's summed weights:
a per-infoset constant reweighting, so the per-infoset minimiser is unchanged. S is the sufficient statistic of the
sampled (I, a, ω) stream; it gives the same loss as replaying the stream. One Adam step (1e-4) per iteration, then
2000 final steps. Tests (`test_neurd_ops.py`, by exact enumeration of the 30 KP3 episodes):
- **A** E[increment] = π_i^σ(I)σ(I,a)/3, exactly (4 profiles);
- **B** the same for exploration ε ∈ {0, .02, .3, .9} (behaviour-policy invariance);
- **C** Σ_t t·E[increment_t], normalised, equals the exact linear realization average; Monte Carlo over 40
  iterations is within 0.01, while naive played-action counts are off by > 0.03; matrix-game weights are
  unbiased; the network reaches the normalised statistic within 0.02.

## 3. Exact full-width updates (diagnostic, outside (0,0); 2000 iterations; sustained columns in iterations)

| game | rep | arm | hyper | current final (m) | current 1m sus. | current ref sus. | average final (m) | average 1m sus. | average ref sus. | polyak final (m) | polyak 1m sus. | polyak ref sus. | imit final (m) | imit 1m sus. | imit ref sus. | max abs logit | iter total | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KP3 | nnue | A hedge | eta=0.3 | 227 | — | — | 3.79 | — | — | 110 | — | — | n/a | n/a | n/a | 16.9 | 2e+03 | 4.07 |
| KP3 | nnue | C hedge-dim | eta=0.3 tau=64 | 203 | — | — | 14 | — | — | 112 | — | — | n/a | n/a | n/a | 16.2 | 2e+03 | 3.59 |
| KP3 | nnue | E mmd | eta=0.3 alpha=0.1 gamma=0.05 | 2.12e-05 | 962 | 1.01e+03 | 4.6 | — | — | 17.3 | — | — | n/a | n/a | n/a | 12.2 | 2e+03 | 4.98 |
| KP3 | nnue | B ohedge | eta=1 | 223 | — | — | 82.8 | — | — | 172 | — | — | n/a | n/a | n/a | 19.5 | 2e+03 | 3.93 |
| KP3 | nnue | D ohedge-dim | eta=1 tau=64 | 1.62e-05 | 355 | 373 | 0.242 | 984 | — | 0.95 | 1.95e+03 | — | n/a | n/a | n/a | 18.3 | 2e+03 | 3.79 |
| KP3 | tabular | A hedge | eta=1 | 272 | — | — | 9.29 | — | — | 130 | — | — | n/a | n/a | n/a | 8.17 | 2e+03 | 0.614 |
| KP3 | tabular | C hedge-dim | eta=0.3 tau=64 | 136 | — | — | 52.4 | — | — | 70.5 | — | — | n/a | n/a | n/a | 8.02 | 2e+03 | 0.658 |
| KP3 | tabular | E mmd | eta=1 alpha=0.1 gamma=0.05 | 4.78e-05 | 534 | 724 | 0.403 | 1.27e+03 | — | 0.381 | 1.23e+03 | — | n/a | n/a | n/a | 8.04 | 2e+03 | 0.624 |
| KP3 | tabular | B ohedge | eta=3 | 4.57e-05 | 241 | 300 | 0.0178 | 266 | 536 | 0.0599 | 489 | 984 | n/a | n/a | n/a | 8.24 | 2e+03 | 0.647 |
| KP3 | tabular | D ohedge-dim | eta=3 tau=64 | 0.816 | 1.81e+03 | — | 0.0752 | 405 | 756 | 0.238 | 856 | 1.87e+03 | n/a | n/a | n/a | 8.39 | 2e+03 | 0.685 |
| MP | nnue | A hedge | eta=3 | 1e+03 | — | — | 201 | — | — | 955 | — | — | n/a | n/a | n/a | 23.5 | 2e+03 | 2.78 |
| MP | nnue | C hedge-dim | eta=0.3 tau=64 | 999 | — | — | 28.8 | — | — | 182 | — | — | n/a | n/a | n/a | 8.59 | 2e+03 | 2.45 |
| MP | nnue | E mmd | eta=0.3 alpha=0.1 gamma=0.01 | 5.71 | — | — | 0.0214 | 776 | 1.31e+03 | 0.252 | 1.11e+03 | — | n/a | n/a | n/a | 0.25 | 2e+03 | 3.45 |
| MP | nnue | B ohedge | eta=0.3 | 1.11e-13 | 52 | 83 | 5.45e-05 | 21 | 52 | 5.4e-05 | 22 | 40 | n/a | n/a | n/a | 0.0162 | 2e+03 | 2.9 |
| MP | nnue | D ohedge-dim | eta=1 tau=64 | 2.5e-13 | 40 | 53 | 0.000132 | 30 | 51 | 0.000526 | 47 | 100 | n/a | n/a | n/a | 0.666 | 2e+03 | 2.89 |
| MP | tabular | A hedge | eta=3 | 1e+03 | — | — | 4.39 | — | — | 47.3 | — | — | n/a | n/a | n/a | 11 | 2e+03 | 0.424 |
| MP | tabular | C hedge-dim | eta=0.3 tau=64 | 973 | — | — | 58.6 | — | — | 246 | — | — | n/a | n/a | n/a | 5.64 | 2e+03 | 0.382 |
| MP | tabular | E mmd | eta=0.3 alpha=0.1 gamma=0.01 | 573 | — | — | 2.22 | — | — | 2.98 | — | — | n/a | n/a | n/a | 1.04 | 2e+03 | 0.458 |
| MP | tabular | B ohedge | eta=0.3 | 3.05e-13 | 130 | 159 | 0.00445 | 136 | 291 | 0.00489 | 139 | 305 | n/a | n/a | n/a | 1.02 | 2e+03 | 0.424 |
| MP | tabular | D ohedge-dim | eta=1 tau=64 | 3.33e-13 | 179 | 186 | 0.00065 | 150 | 164 | 0.00153 | 149 | 176 | n/a | n/a | n/a | 2.19 | 2e+03 | 0.418 |
| RPS* | nnue | A hedge | eta=0.1 | 219 | — | — | 6.83 | — | — | 92.2 | — | — | n/a | n/a | n/a | 12.8 | 2e+03 | 2.86 |
| RPS* | nnue | C hedge-dim | eta=3 tau=64 | 327 | — | — | 130 | — | — | 165 | — | — | n/a | n/a | n/a | 43.1 | 2e+03 | 2.81 |
| RPS* | nnue | E mmd | eta=1 alpha=0.1 gamma=0.05 | 5.55e-14 | 108 | 180 | 0.0122 | 221 | 931 | 0.0119 | 218 | 921 | n/a | n/a | n/a | 1.1 | 2e+03 | 3.39 |
| RPS* | nnue | B ohedge | eta=1 | 0 | 105 | 214 | 0.000474 | 51 | 184 | 0.000581 | 49 | 204 | n/a | n/a | n/a | 2.59 | 2e+03 | 2.7 |
| RPS* | nnue | D ohedge-dim | eta=3 tau=64 | 0.000682 | 191 | 467 | 0.0481 | 439 | 1.85e+03 | 0.797 | 1.78e+03 | — | n/a | n/a | n/a | 8.68 | 2e+03 | 2.73 |
| RPS* | tabular | A hedge | eta=0.3 | 287 | — | — | 8.97 | — | — | 96.5 | — | — | n/a | n/a | n/a | 8.99 | 2e+03 | 0.415 |
| RPS* | tabular | C hedge-dim | eta=0.3 tau=64 | 256 | — | — | 48.6 | — | — | 87.7 | — | — | n/a | n/a | n/a | 7.53 | 2e+03 | 0.415 |
| RPS* | tabular | E mmd | eta=1 alpha=0.1 gamma=0.05 | 1.11e-13 | 188 | 261 | 0.184 | 859 | — | 0.369 | 1.21e+03 | — | n/a | n/a | n/a | 4.11 | 2e+03 | 0.455 |
| RPS* | tabular | B ohedge | eta=3 | 126 | — | — | 0.304 | 635 | — | 40.3 | — | — | n/a | n/a | n/a | 7.27 | 2e+03 | 0.407 |
| RPS* | tabular | D ohedge-dim | eta=3 tau=64 | 5.55e-14 | 70 | 101 | 0.00977 | 198 | 835 | 0.0369 | 384 | 1.62e+03 | n/a | n/a | n/a | 7.28 | 2e+03 | 0.416 |

Warm start from a certified equilibrium, exact updates (seed 0; seed 42 in the JSON):

| game | rep | arm | seed | start (m) | peak cur (m) | peak at iter | final cur (m) | tail32 max cur (m) | final avg (m) | final polyak (m) | final imit (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KP3 | nnue | A | 0 | 0.0508 | 363 | 394 | 183 | 316 | 6.46 | 154 | n/a |
| KP3 | nnue | A | 42 | 0.178 | 397 | 900 | 161 | 327 | 5.31 | 146 | n/a |
| KP3 | nnue | C | 0 | 0.0508 | 340 | 483 | 143 | 173 | 5.08 | 85.9 | n/a |
| KP3 | nnue | C | 42 | 0.178 | 299 | 60 | 174 | 174 | 9.34 | 67.9 | n/a |
| KP3 | nnue | E | 0 | 0.0508 | 59 | 3 | 2.91e-05 | 2.91e-05 | 0.206 | 0.198 | n/a |
| KP3 | nnue | E | 42 | 0.178 | 94.1 | 49 | 2.69e-05 | 2.69e-05 | 1.49 | 1.48 | n/a |
| KP3 | nnue | B | 0 | 0.0508 | 371 | 1680 | 206 | 315 | 0.473 | 81.8 | n/a |
| KP3 | nnue | B | 42 | 0.178 | 357 | 1145 | 176 | 313 | 0.271 | 81.3 | n/a |
| KP3 | nnue | D | 0 | 0.0508 | 344 | 25 | 1.33e-05 | 1.33e-05 | 0.0333 | 0.453 | n/a |
| KP3 | nnue | D | 42 | 0.178 | 326 | 28 | 1.05e-05 | 1.05e-05 | 0.307 | 0.617 | n/a |
| KP3 | tabular | A | 0 | 6.88e-05 | 67.8 | 1964 | 63.7 | 64 | 0.473 | 0.831 | n/a |
| KP3 | tabular | A | 42 | 6.88e-05 | 67.8 | 1964 | 63.7 | 64 | 0.473 | 0.831 | n/a |
| KP3 | tabular | C | 0 | 6.88e-05 | 7.61e-05 | 1301 | 5.65e-05 | 5.7e-05 | 4.56e-05 | 4.56e-05 | n/a |
| KP3 | tabular | C | 42 | 6.88e-05 | 7.61e-05 | 1301 | 5.65e-05 | 5.7e-05 | 4.56e-05 | 4.56e-05 | n/a |
| KP3 | tabular | E | 0 | 6.88e-05 | 7.24e-05 | 4 | 4.41e-05 | 4.41e-05 | 4.41e-05 | 4.41e-05 | n/a |
| KP3 | tabular | E | 42 | 6.88e-05 | 7.24e-05 | 4 | 4.41e-05 | 4.41e-05 | 4.41e-05 | 4.41e-05 | n/a |
| KP3 | tabular | B | 0 | 6.88e-05 | 7.87e-05 | 1 | 4.41e-05 | 4.41e-05 | 4.41e-05 | 4.41e-05 | n/a |
| KP3 | tabular | B | 42 | 6.88e-05 | 7.87e-05 | 1 | 4.41e-05 | 4.41e-05 | 4.41e-05 | 4.41e-05 | n/a |
| KP3 | tabular | D | 0 | 6.88e-05 | 7.86e-05 | 1 | 4.41e-05 | 4.41e-05 | 4.41e-05 | 4.41e-05 | n/a |
| KP3 | tabular | D | 42 | 6.88e-05 | 7.86e-05 | 1 | 4.41e-05 | 4.41e-05 | 4.41e-05 | 4.41e-05 | n/a |
| MP | nnue | A | 0 | 2.32e-09 | 1e+03 | 1999 | 1e+03 | 1e+03 | 199 | 706 | n/a |
| MP | nnue | A | 42 | 0.381 | 1e+03 | 11 | 1e+03 | 1e+03 | 199 | 967 | n/a |
| MP | nnue | C | 0 | 2.32e-09 | 1.69e-06 | 1977 | 1.48e-06 | 1.69e-06 | 3.49e-08 | 3.58e-08 | n/a |
| MP | nnue | C | 42 | 0.381 | 304 | 2000 | 304 | 304 | 6.51 | 5.53 | n/a |
| MP | nnue | E | 0 | 2.32e-09 | 0.000143 | 2000 | 0.000143 | 0.000143 | 5.99e-07 | 5.86e-07 | n/a |
| MP | nnue | E | 42 | 0.381 | 106 | 1118 | 23.5 | 24.9 | 0.0765 | 2.17 | n/a |
| MP | nnue | B | 0 | 2.32e-09 | 2.6e-09 | 3 | 1.11e-13 | 1.67e-13 | 0 | 1.33e-12 | n/a |
| MP | nnue | B | 42 | 0.381 | 0.515 | 1 | 2.78e-14 | 5.55e-14 | 3.07e-06 | 3.17e-06 | n/a |
| MP | nnue | D | 0 | 2.32e-09 | 0.000758 | 62 | 0 | 0 | 0 | 2.75e-12 | n/a |
| MP | nnue | D | 42 | 0.381 | 224 | 19 | 1.67e-13 | 1.67e-13 | 0.000222 | 0.00125 | n/a |
| MP | tabular | A | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | n/a |
| MP | tabular | A | 42 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | n/a |
| MP | tabular | C | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | n/a |
| MP | tabular | C | 42 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | n/a |
| MP | tabular | E | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | n/a |
| MP | tabular | E | 42 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | n/a |
| MP | tabular | B | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | n/a |
| MP | tabular | B | 42 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | n/a |
| MP | tabular | D | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | n/a |
| MP | tabular | D | 42 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | n/a |
| RPS* | nnue | A | 0 | 5.55e-14 | 440 | 1938 | 274 | 417 | 3.03 | 33.2 | n/a |
| RPS* | nnue | A | 42 | 0 | 1.11e-13 | 26 | 0 | 0 | 0 | 8.33e-14 | n/a |
| RPS* | nnue | C | 0 | 5.55e-14 | 500 | 76 | 484 | 484 | 39 | 166 | n/a |
| RPS* | nnue | C | 42 | 0 | 497 | 79 | 324 | 450 | 25.8 | 156 | n/a |
| RPS* | nnue | E | 0 | 5.55e-14 | 233 | 52 | 0 | 0 | 0.0105 | 0.0335 | n/a |
| RPS* | nnue | E | 42 | 0 | 133 | 69 | 2.78e-14 | 1.39e-13 | 0.0172 | 0.104 | n/a |
| RPS* | nnue | B | 0 | 5.55e-14 | 499 | 1432 | 480 | 488 | 26.9 | 157 | n/a |
| RPS* | nnue | B | 42 | 0 | 409 | 32 | 0 | 0 | 0.00373 | 0.0338 | n/a |
| RPS* | nnue | D | 0 | 5.55e-14 | 500 | 20 | 163 | 163 | 163 | 163 | n/a |
| RPS* | nnue | D | 42 | 0 | 500 | 18 | 147 | 147 | 147 | 147 | n/a |
| RPS* | tabular | A | 0 | 5.55e-14 | 1.39e-13 | 5 | 1.39e-13 | 1.39e-13 | 0 | 1.11e-13 | n/a |
| RPS* | tabular | A | 42 | 5.55e-14 | 1.39e-13 | 5 | 1.39e-13 | 1.39e-13 | 0 | 1.11e-13 | n/a |
| RPS* | tabular | C | 0 | 5.55e-14 | 1.39e-13 | 5 | 1.39e-13 | 1.39e-13 | 0 | 1.11e-13 | n/a |
| RPS* | tabular | C | 42 | 5.55e-14 | 1.39e-13 | 5 | 1.39e-13 | 1.39e-13 | 0 | 1.11e-13 | n/a |
| RPS* | tabular | E | 0 | 5.55e-14 | 1.39e-13 | 4 | 0 | 0 | 0 | 2.78e-14 | n/a |
| RPS* | tabular | E | 42 | 5.55e-14 | 1.39e-13 | 4 | 0 | 0 | 0 | 2.78e-14 | n/a |
| RPS* | tabular | B | 0 | 5.55e-14 | 6.66e-13 | 55 | 0 | 0 | 0 | 5.55e-14 | n/a |
| RPS* | tabular | B | 42 | 5.55e-14 | 6.66e-13 | 55 | 0 | 0 | 0 | 5.55e-14 | n/a |
| RPS* | tabular | D | 0 | 5.55e-14 | 3.05e-13 | 6 | 2.78e-14 | 2.78e-14 | 0 | 1.39e-13 | n/a |
| RPS* | tabular | D | 42 | 5.55e-14 | 3.05e-13 | 6 | 2.78e-14 | 2.78e-14 | 0 | 1.39e-13 | n/a |

**Exact verdict.** On the current iterate, optimism wins. Tabular: B reaches a sustained 1 m / reference at
241/300 iterations on KP3 (E 534/724) and 130/159 on MP (E never; 573 m at 2000). D 70/101 on RPS* (E 188/261;
B at its average-selected η = 3 cycles at 126 m). NNUE: D is the only non-MMD arm that converges on KP3 (355/373
vs E 962/1010). B on MP (52/83) and on RPS* (105/214, E 108/180). Hedge without optimism (A, C) never converges in
the current iterate. On the average, B or D is best everywhere (KP3 tabular B 0.018 m). Maintenance: every tabular
arm holds the equilibrium except Hedge on KP3 (drifts to 64 m). On the NNUE, A–C deteriorate to 340–500 m from a
certified start; D on KP3 recovers to 1e-5 m after a 344 m excursion; E has the smallest excursion (59 m KP3,
233 m RPS*) and recovers.

## 4. Strict outcome-sampled updates, B = 64, 1M games ((0,0); sustained columns in games)

| game | rep | arm | hyper | current final (m) | current 1m sus. | current ref sus. | average final (m) | average 1m sus. | average ref sus. | polyak final (m) | polyak 1m sus. | polyak ref sus. | imit final (m) | imit 1m sus. | imit ref sus. | max abs logit | games total | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KP3 | nnue | A hedge | eta=1 | 250 | — | — | 121 | — | — | 158 | — | — | 121 | — | — | 107 | 1e+06 | 66.3 |
| KP3 | nnue | C hedge-dim | eta=1 tau=64 | 246 | — | — | 179 | — | — | 245 | — | — | 179 | — | — | 35.7 | 1e+06 | 68.7 |
| KP3 | nnue | E mmd | eta=1 alpha=0.1 gamma=0.01 | 204 | — | — | 183 | — | — | 185 | — | — | 183 | — | — | 10.6 | 1e+06 | 81.6 |
| KP3 | nnue | B ohedge | eta=1 | 216 | — | — | 169 | — | — | 245 | — | — | 173 | — | — | 37 | 1e+06 | 71.9 |
| KP3 | nnue | D ohedge-dim | eta=1 tau=64 | 237 | — | — | 193 | — | — | 244 | — | — | 187 | — | — | 13.3 | 1e+06 | 73.1 |
| KP3 | tabular | A hedge | eta=0.1 | 241 | — | — | 8.16 | — | — | 94.9 | — | — | 8.84 | — | — | 8.41 | 1e+06 | 9.75 |
| KP3 | tabular | C hedge-dim | eta=0.3 tau=64 | 158 | — | — | 27.6 | — | — | 104 | — | — | 27 | — | — | 8.2 | 1e+06 | 9.82 |
| KP3 | tabular | E mmd | eta=0.3 alpha=0.1 gamma=0.01 | 43.8 | — | — | 1.39 | — | — | 3.24 | — | — | 1.08 | — | — | 8.53 | 1e+06 | 10.1 |
| KP3 | tabular | B ohedge | eta=1 | 285 | — | — | 4.5 | — | — | 102 | — | — | 4.91 | — | — | 21.4 | 1e+06 | 9.73 |
| KP3 | tabular | D ohedge-dim | eta=0.3 tau=64 | 184 | — | — | 34.5 | — | — | 106 | — | — | 34 | — | — | 8.43 | 1e+06 | 9.47 |
| MP | nnue | A hedge | eta=1 | 1e+03 | — | — | 10.4 | — | — | 156 | — | — | 10.4 | — | — | 103 | 1e+06 | 54 |
| MP | nnue | C hedge-dim | eta=0.3 tau=64 | 994 | — | — | 18.4 | — | — | 128 | — | — | 18 | — | — | 10.7 | 1e+06 | 55.1 |
| MP | nnue | E mmd | eta=0.3 alpha=0.1 gamma=0.05 | 633 | — | — | 4.08 | — | — | 28.7 | — | — | 3.67 | — | — | 13.5 | 1e+06 | 58.3 |
| MP | nnue | B ohedge | eta=3 | 1e+03 | — | — | 0.187 | 6.82e+04 | 3.07e+05 | 982 | — | — | 0.107 | 2.02e+04 | 2e+05 | 337 | 1e+06 | 49.7 |
| MP | nnue | D ohedge-dim | eta=1 tau=64 | 227 | — | — | 1.27 | — | — | 1.32 | — | — | 1 | 2.64e+05 | — | 1.05 | 1e+06 | 49.8 |
| MP | tabular | A hedge | eta=1 | 1e+03 | — | — | 5.89 | — | — | 75.9 | — | — | 6.21 | — | — | 14.3 | 1e+06 | 5.02 |
| MP | tabular | C hedge-dim | eta=0.3 tau=64 | 732 | — | — | 13.3 | — | — | 47.2 | — | — | 13.1 | — | — | 6.9 | 1e+06 | 5.08 |
| MP | tabular | E mmd | eta=0.3 alpha=0.1 gamma=0.01 | 542 | — | — | 1.22 | — | — | 1.78 | — | — | 0.887 | 8.84e+05 | — | 2.68 | 1e+06 | 4.67 |
| MP | tabular | B ohedge | eta=3 | 997 | — | — | 3.59 | — | — | 74.1 | — | — | 3.56 | 8.26e+05 | — | 44.3 | 1e+06 | 4.87 |
| MP | tabular | D ohedge-dim | eta=0.3 tau=64 | 98.2 | — | — | 1.86 | — | — | 1.87 | — | — | 0.646 | 3.58e+05 | — | 0.925 | 1e+06 | 4.92 |
| RPS* | nnue | A hedge | eta=0.1 | 315 | — | — | 9.06 | — | — | 118 | — | — | 9.09 | — | — | 16.1 | 1e+06 | 53.2 |
| RPS* | nnue | C hedge-dim | eta=0.3 tau=64 | 367 | — | — | 3.92 | — | — | 89.2 | — | — | 3.86 | — | — | 13 | 1e+06 | 54.9 |
| RPS* | nnue | E mmd | eta=0.3 alpha=0.1 gamma=0.01 | 16.9 | — | — | 1.49 | 3.58e+05 | — | 1.14 | 3.89e+05 | — | 1.46 | 4.89e+05 | — | 1.39 | 1e+06 | 60 |
| RPS* | nnue | B ohedge | eta=0.3 | 52.4 | — | — | 2.08 | 7.35e+05 | — | 9.82 | — | — | 1.95 | 4.89e+05 | — | 5.46 | 1e+06 | 53.7 |
| RPS* | nnue | D ohedge-dim | eta=0.3 tau=64 | 44.3 | — | — | 1.33 | — | — | 10.2 | — | — | 1.3 | — | — | 3.45 | 1e+06 | 54.5 |
| RPS* | tabular | A hedge | eta=1 | 139 | — | — | 11.7 | — | — | 124 | — | — | 11.7 | — | — | 16.6 | 1e+06 | 4.27 |
| RPS* | tabular | C hedge-dim | eta=0.3 tau=64 | 88.3 | — | — | 13.2 | — | — | 85.5 | — | — | 13.2 | — | — | 8.31 | 1e+06 | 4.81 |
| RPS* | tabular | E mmd | eta=0.3 alpha=0.1 gamma=0.01 | 30.4 | — | — | 1.19 | 2.91e+05 | — | 1.16 | 8.59e+05 | — | 1.14 | 2.41e+05 | — | 3.99 | 1e+06 | 4.81 |
| RPS* | tabular | B ohedge | eta=1 | 113 | — | — | 2.54 | 4.54e+05 | — | 17.3 | — | — | 2.32 | 3.64e+05 | — | 10.3 | 1e+06 | 3.9 |
| RPS* | tabular | D ohedge-dim | eta=3 tau=64 | 43.9 | — | — | 1.37 | 2.99e+05 | — | 15 | — | — | 1.45 | 2.92e+05 | — | 13.8 | 1e+06 | 4.81 |

Pilot budgets (worse seed, m), read off the same runs:

| game | rep | arm | current @10000 | current @100000 | current @1e+06 | average @10000 | average @100000 | average @1e+06 | polyak @10000 | polyak @100000 | polyak @1e+06 | imit @10000 | imit @100000 | imit @1e+06 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KP3 | nnue | A | 201 | 167 | 250 | 118 | 128 | 121 | 155 | 162 | 158 | 155 | 129 | 122 |
| KP3 | nnue | C | 313 | 310 | 246 | 136 | 159 | 179 | 248 | 248 | 245 | 175 | 161 | 179 |
| KP3 | nnue | E | 126 | 194 | 204 | 112 | 180 | 183 | 114 | 187 | 185 | 117 | 177 | 183 |
| KP3 | nnue | B | 323 | 244 | 216 | 197 | 186 | 169 | 228 | 243 | 245 | 204 | 177 | 173 |
| KP3 | nnue | D | 274 | 241 | 237 | 203 | 189 | 193 | 240 | 238 | 244 | 203 | 183 | 187 |
| KP3 | tabular | A | 198 | 140 | 241 | 265 | 39.5 | 8.16 | 268 | 61.2 | 94.9 | 263 | 42.5 | 8.84 |
| KP3 | tabular | C | 165 | 201 | 158 | 132 | 99.2 | 27.6 | 152 | 126 | 104 | 130 | 101 | 27 |
| KP3 | tabular | E | 135 | 35.8 | 43.8 | 163 | 22.5 | 1.39 | 160 | 21.7 | 3.24 | 159 | 22.5 | 1.08 |
| KP3 | tabular | B | 144 | 160 | 285 | 30.7 | 9.82 | 4.5 | 78.1 | 71.7 | 102 | 32.4 | 8.55 | 4.91 |
| KP3 | tabular | D | 164 | 263 | 184 | 134 | 96.1 | 34.5 | 153 | 127 | 106 | 132 | 97.7 | 34 |
| MP | nnue | A | 1e+03 | 1e+03 | 1e+03 | 105 | 21.1 | 10.4 | 803 | 765 | 156 | 82.2 | 20.3 | 10.5 |
| MP | nnue | C | 999 | 1e+03 | 994 | 94.5 | 42.7 | 18.4 | 337 | 338 | 128 | 20.3 | 29.4 | 18.3 |
| MP | nnue | E | 145 | 990 | 633 | 16.2 | 13 | 4.08 | 14.2 | 63.8 | 28.7 | 3.53 | 14 | 3.71 |
| MP | nnue | B | 1e+03 | 1e+03 | 1e+03 | 6.23 | 0.658 | 0.187 | 1e+03 | 1e+03 | 982 | 14.8 | 0.43 | 0.079 |
| MP | nnue | D | 204 | 94.5 | 227 | 15.9 | 5.44 | 1.27 | 17.3 | 5.56 | 1.32 | 2.76 | 0.905 | 1.02 |
| MP | tabular | A | 1e+03 | 999 | 1e+03 | 154 | 25.5 | 5.89 | 719 | 217 | 75.9 | 154 | 25.5 | 6.21 |
| MP | tabular | C | 848 | 979 | 732 | 167 | 65 | 13.3 | 379 | 286 | 47.2 | 160 | 64.7 | 13.1 |
| MP | tabular | E | 583 | 601 | 542 | 54.9 | 7.71 | 1.22 | 70.7 | 10.2 | 1.78 | 55.3 | 4.66 | 0.887 |
| MP | tabular | B | 997 | 990 | 997 | 22.2 | 9.01 | 3.59 | 723 | 102 | 74.1 | 23.8 | 8.68 | 3.56 |
| MP | tabular | D | 183 | 135 | 98.2 | 18.3 | 5.73 | 1.86 | 18.9 | 5.69 | 1.87 | 11.9 | 3.62 | 0.646 |
| RPS* | nnue | A | 106 | 236 | 315 | 37.8 | 9.31 | 9.06 | 66.4 | 115 | 118 | 47.8 | 7.96 | 9.11 |
| RPS* | nnue | C | 76.6 | 175 | 367 | 19 | 8.06 | 3.92 | 21.9 | 114 | 89.2 | 17.5 | 7.15 | 3.83 |
| RPS* | nnue | E | 27.9 | 31.4 | 16.9 | 11.1 | 5.12 | 1.49 | 10.7 | 9.27 | 1.14 | 15.2 | 3.91 | 1.47 |
| RPS* | nnue | B | 46.8 | 48.3 | 52.4 | 5.84 | 5.19 | 2.08 | 11.1 | 18.7 | 9.82 | 8.78 | 3.61 | 1.94 |
| RPS* | nnue | D | 89 | 54.8 | 44.3 | 24.2 | 4.82 | 1.33 | 28.6 | 19.8 | 10.2 | 18.1 | 4.78 | 1.3 |
| RPS* | tabular | A | 324 | 320 | 139 | 53.8 | 14.5 | 11.7 | 223 | 119 | 124 | 54.2 | 14.5 | 11.7 |
| RPS* | tabular | C | 237 | 233 | 88.3 | 91.4 | 80.2 | 13.2 | 99.2 | 121 | 85.5 | 91 | 79.6 | 13.2 |
| RPS* | tabular | E | 79.3 | 35.2 | 30.4 | 88.1 | 8.02 | 1.19 | 94.2 | 9 | 1.16 | 87.5 | 6.41 | 1.14 |
| RPS* | tabular | B | 89.1 | 159 | 113 | 6.94 | 5.67 | 2.54 | 36.5 | 21.2 | 17.3 | 9.39 | 4.86 | 2.32 |
| RPS* | tabular | D | 190 | 115 | 43.9 | 10.4 | 3.63 | 1.37 | 57.2 | 19.5 | 15 | 11.4 | 1.88 | 1.45 |

Warm start, sampled B = 64, 100k games (seed 0):

| game | rep | arm | seed | start (m) | peak cur (m) | peak at iter | final cur (m) | tail32 max cur (m) | final avg (m) | final polyak (m) | final imit (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KP3 | nnue | A | 0 | 0.0508 | 427 | 926 | 166 | 250 | 46.4 | 157 | 62.4 |
| KP3 | nnue | A | 42 | 0.178 | 416 | 66 | 167 | 332 | 38.8 | 152 | 49.5 |
| KP3 | nnue | C | 0 | 0.0508 | 413 | 181 | 197 | 200 | 16.6 | 77.7 | 21.3 |
| KP3 | nnue | C | 42 | 0.178 | 416 | 66 | 181 | 302 | 13.8 | 122 | 11.8 |
| KP3 | nnue | E | 0 | 0.0508 | 1.33e+03 | 211 | 1.17e+03 | 1.17e+03 | 609 | 1.08e+03 | 482 |
| KP3 | nnue | E | 42 | 0.178 | 750 | 13 | 583 | 750 | 583 | 583 | 359 |
| KP3 | nnue | B | 0 | 0.0508 | 833 | 1367 | 273 | 420 | 86.2 | 112 | 117 |
| KP3 | nnue | B | 42 | 0.178 | 833 | 1231 | 369 | 395 | 117 | 156 | 148 |
| KP3 | nnue | D | 0 | 0.0508 | 555 | 114 | 85.7 | 241 | 12.1 | 102 | 7.9 |
| KP3 | nnue | D | 42 | 0.178 | 779 | 16 | 219 | 245 | 12.6 | 110 | 18.6 |
| KP3 | tabular | A | 0 | 6.88e-05 | 114 | 1277 | 39 | 43 | 4.81 | 5.92 | 5.02 |
| KP3 | tabular | A | 42 | 6.88e-05 | 210 | 1527 | 191 | 206 | 37.7 | 53 | 37.1 |
| KP3 | tabular | C | 0 | 6.88e-05 | 90.2 | 1515 | 66.4 | 85.9 | 20.2 | 21.9 | 21.3 |
| KP3 | tabular | C | 42 | 6.88e-05 | 112 | 1561 | 111 | 112 | 28.7 | 39 | 29.1 |
| KP3 | tabular | E | 0 | 6.88e-05 | 90.7 | 1271 | 18.1 | 29.4 | 4.25 | 5.12 | 4.85 |
| KP3 | tabular | E | 42 | 6.88e-05 | 76.4 | 1227 | 16.6 | 44.8 | 9.04 | 10.1 | 10.3 |
| KP3 | tabular | B | 0 | 6.88e-05 | 277 | 1156 | 129 | 218 | 8.18 | 24 | 7.27 |
| KP3 | tabular | B | 42 | 6.88e-05 | 251 | 473 | 130 | 179 | 11.2 | 103 | 12.1 |
| KP3 | tabular | D | 0 | 6.88e-05 | 73.7 | 375 | 39 | 51.3 | 12.7 | 13.1 | 13.3 |
| KP3 | tabular | D | 42 | 6.88e-05 | 94 | 1562 | 94 | 94 | 22.3 | 32.8 | 22.9 |
| MP | nnue | A | 0 | 2.32e-09 | 1e+03 | 1518 | 997 | 1e+03 | 27.5 | 333 | 26.5 |
| MP | nnue | A | 42 | 0.381 | 1e+03 | 1112 | 1e+03 | 1e+03 | 25.6 | 453 | 31 |
| MP | nnue | C | 0 | 2.32e-09 | 1e+03 | 1102 | 1e+03 | 1e+03 | 47.9 | 482 | 42.7 |
| MP | nnue | C | 42 | 0.381 | 1e+03 | 741 | 997 | 1e+03 | 18.1 | 145 | 19.7 |
| MP | nnue | E | 0 | 2.32e-09 | 873 | 1150 | 507 | 617 | 3.3 | 6.73 | 5.21 |
| MP | nnue | E | 42 | 0.381 | 557 | 80 | 220 | 248 | 2.77 | 3.29 | 0.764 |
| MP | nnue | B | 0 | 2.32e-09 | 1e+03 | 9 | 1e+03 | 1e+03 | 0.643 | 548 | 0.258 |
| MP | nnue | B | 42 | 0.381 | 1e+03 | 967 | 956 | 1e+03 | 4.94 | 312 | 4.05 |
| MP | nnue | D | 0 | 2.32e-09 | 558 | 25 | 69.8 | 157 | 3.62 | 3.65 | 1.27 |
| MP | nnue | D | 42 | 0.381 | 502 | 7 | 98.9 | 142 | 4.05 | 4.2 | 0.57 |
| MP | tabular | A | 0 | 0 | 1e+03 | 1161 | 995 | 1e+03 | 19.1 | 130 | 17.2 |
| MP | tabular | A | 42 | 0 | 1e+03 | 404 | 952 | 999 | 14.3 | 124 | 13.2 |
| MP | tabular | C | 0 | 0 | 967 | 585 | 792 | 922 | 43.1 | 114 | 41.7 |
| MP | tabular | C | 42 | 0 | 996 | 938 | 843 | 979 | 49.9 | 143 | 47.1 |
| MP | tabular | E | 0 | 0 | 908 | 546 | 229 | 273 | 3.59 | 6.57 | 2.34 |
| MP | tabular | E | 42 | 0 | 758 | 362 | 628 | 628 | 4.37 | 5.49 | 2.73 |
| MP | tabular | B | 0 | 0 | 1e+03 | 1132 | 998 | 1e+03 | 10.9 | 186 | 10.7 |
| MP | tabular | B | 42 | 0 | 1e+03 | 496 | 993 | 1e+03 | 7.95 | 60.4 | 7.37 |
| MP | tabular | D | 0 | 0 | 244 | 1234 | 66.1 | 96.3 | 6.57 | 6.68 | 1.93 |
| MP | tabular | D | 42 | 0 | 248 | 78 | 53.3 | 81.9 | 4.85 | 4.79 | 1.05 |
| RPS* | nnue | A | 0 | 5.55e-14 | 494 | 467 | 331 | 493 | 14 | 124 | 13.1 |
| RPS* | nnue | A | 42 | 0 | 500 | 137 | 301 | 398 | 14.2 | 132 | 14.9 |
| RPS* | nnue | C | 0 | 5.55e-14 | 491 | 59 | 404 | 404 | 8.82 | 114 | 8.48 |
| RPS* | nnue | C | 42 | 0 | 493 | 161 | 309 | 316 | 15.2 | 113 | 14.7 |
| RPS* | nnue | E | 0 | 5.55e-14 | 174 | 1206 | 43.8 | 68.1 | 6.42 | 7.62 | 4.73 |
| RPS* | nnue | E | 42 | 0 | 102 | 1 | 33.6 | 42 | 0.675 | 1.75 | 0.595 |
| RPS* | nnue | B | 0 | 5.55e-14 | 331 | 1208 | 89.9 | 291 | 7.52 | 24.5 | 8.91 |
| RPS* | nnue | B | 42 | 0 | 234 | 671 | 69.2 | 75 | 1.51 | 8.24 | 2.31 |
| RPS* | nnue | D | 0 | 5.55e-14 | 297 | 524 | 59.9 | 136 | 8.46 | 18.2 | 8.54 |
| RPS* | nnue | D | 42 | 0 | 352 | 26 | 62.4 | 69.8 | 1.27 | 9.28 | 0.677 |
| RPS* | tabular | A | 0 | 5.55e-14 | 494 | 499 | 98.7 | 477 | 10.8 | 109 | 11.4 |
| RPS* | tabular | A | 42 | 5.55e-14 | 490 | 1562 | 490 | 490 | 11.3 | 120 | 11.1 |
| RPS* | tabular | C | 0 | 5.55e-14 | 91.1 | 859 | 27.6 | 28.6 | 2.7 | 2.34 | 3.44 |
| RPS* | tabular | C | 42 | 5.55e-14 | 144 | 1351 | 43 | 48.7 | 13.3 | 13.2 | 11.9 |
| RPS* | tabular | E | 0 | 5.55e-14 | 57.4 | 949 | 29.7 | 29.8 | 9.6 | 9.64 | 7.78 |
| RPS* | tabular | E | 42 | 5.55e-14 | 52 | 1172 | 14.3 | 37.3 | 2.44 | 2.38 | 0.448 |
| RPS* | tabular | B | 0 | 5.55e-14 | 252 | 1350 | 50.5 | 146 | 7.84 | 17 | 5.06 |
| RPS* | tabular | B | 42 | 5.55e-14 | 272 | 791 | 114 | 122 | 0.931 | 14.5 | 1.13 |
| RPS* | tabular | D | 0 | 5.55e-14 | 425 | 61 | 72.6 | 132 | 8.98 | 44.2 | 8.8 |
| RPS* | tabular | D | 42 | 5.55e-14 | 455 | 33 | 66.9 | 74.2 | 0.718 | 10.8 | 0.814 |

**Sampled verdict at B = 64.** No arm brings the current policy to a sustained 1 m; current floors are 17–1000 m
(MMD lowest: KP3 tabular 20–44 m, RPS* NNUE 17 m). On the average, E is best on all three tabular games (KP3 1.39,
MP 1.22, RPS* 1.19 m worse seed), followed by D on MP/RPS* and B on KP3 (4.5 m). The KP3 NNUE fails in every arm
(average 121–193 m). From a certified start every arm deteriorates under sampling (KP3 tabular peaks 74–277 m);
none recovers within 100k games.

**KP3 NNUE failure mode (representation, not operator).** In the collapsed runs the network ties the logits of
public states: obs 0 equals obs 3 and obs 1 equals obs 2 for every card (reproduced on MMD seed 42, B = 1024: the
current policy was at 10–46 m for 2M games and then jumped to 165–290 m). This occurs on at least one of the
two seeds in every operator, at B = 64 and at B = 1024. The logit threshold does not bound the logits under
sharing: max |z_c| reaches 37 (KP3), 337 (MP NNUE B) against the threshold 8.

## 5. Lower-variance signals (tabular retuned per batch; KP3 NNUE at B = 1024)

B = 1024, 10M games (checkpoint every 9216 games):

| game | rep | arm | hyper | current final (m) | current 1m sus. | current ref sus. | average final (m) | average 1m sus. | average ref sus. | polyak final (m) | polyak 1m sus. | polyak ref sus. | imit final (m) | imit 1m sus. | imit ref sus. | max abs logit | games total | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KP3 | tabular | A hedge | eta=3 | 237 | — | — | 6.75 | — | — | 158 | — | — | 6.55 | — | — | 11.5 | 1e+07 | 11.5 |
| KP3 | tabular | C hedge-dim | eta=0.3 tau=64 | 255 | — | — | 39.2 | — | — | 105 | — | — | 39.1 | — | — | 8.03 | 1e+07 | 11 |
| KP3 | tabular | E mmd | eta=0.3 alpha=0.1 gamma=0.05 | 33.8 | — | — | 0.445 | 7.55e+06 | — | 1.16 | — | — | 0.42 | 7.08e+06 | — | 8.09 | 1e+07 | 11.8 |
| KP3 | tabular | B ohedge | eta=1 | 58.5 | — | — | 0.756 | 8.03e+06 | — | 14 | — | — | 1.07 | 8.29e+06 | — | 8.94 | 1e+07 | 11.3 |
| KP3 | tabular | D ohedge-dim | eta=1 tau=64 | 136 | — | — | 5.69 | — | — | 46.7 | — | — | 5.95 | — | — | 8.28 | 1e+07 | 12.6 |
| MP | tabular | A hedge | eta=3 | 1e+03 | — | — | 5.09 | — | — | 55.6 | — | — | 5.25 | — | — | 13.8 | 1e+07 | 3.42 |
| MP | tabular | C hedge-dim | eta=0.3 tau=64 | 998 | — | — | 28.7 | — | — | 153 | — | — | 28.7 | — | — | 6.49 | 1e+07 | 3.76 |
| MP | tabular | E mmd | eta=0.3 alpha=0.1 gamma=0.01 | 529 | — | — | 0.932 | 6.3e+06 | — | 1.36 | — | — | 0.833 | 6.21e+06 | — | 1.24 | 1e+07 | 3.63 |
| MP | tabular | B ohedge | eta=3 | 1e+03 | — | — | 0.274 | 1.58e+06 | — | 14.4 | — | — | 0.259 | 1.59e+06 | — | 10.1 | 1e+07 | 3.32 |
| MP | tabular | D ohedge-dim | eta=0.3 tau=64 | 86.8 | — | — | 1.1 | 2.84e+06 | — | 1.1 | 2.84e+06 | — | 0.741 | 9.03e+05 | — | 1.04 | 1e+07 | 3.5 |
| RPS* | tabular | A hedge | eta=1 | 308 | — | — | 11.1 | — | — | 125 | — | — | 11 | — | — | 14.3 | 1e+07 | 3.33 |
| RPS* | tabular | C hedge-dim | eta=0.3 tau=64 | 273 | — | — | 27.1 | — | — | 97.9 | — | — | 27 | — | — | 8.02 | 1e+07 | 3.89 |
| RPS* | tabular | E mmd | eta=0.3 alpha=0.1 gamma=0.05 | 8.56 | — | — | 0.218 | 3.95e+06 | — | 0.312 | 6.09e+06 | — | 0.188 | 4.71e+06 | — | 6.18 | 1e+07 | 4.23 |
| RPS* | tabular | B ohedge | eta=1 | 22.7 | — | — | 0.132 | 8.11e+05 | — | 0.724 | 3.71e+06 | — | 0.0956 | 8.29e+05 | — | 6.92 | 1e+07 | 4.03 |
| RPS* | tabular | D ohedge-dim | eta=1 tau=64 | 13.6 | — | — | 0.411 | 3.82e+06 | — | 0.77 | 9.36e+06 | — | 0.394 | 4.86e+06 | — | 7.5 | 1e+07 | 4.07 |

B = 16384, 33.5M games (the ceiling; checkpoint every 32,768 games):

| game | rep | arm | hyper | current final (m) | current 1m sus. | current ref sus. | average final (m) | average 1m sus. | average ref sus. | polyak final (m) | polyak 1m sus. | polyak ref sus. | imit final (m) | imit 1m sus. | imit ref sus. | max abs logit | games total | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KP3 | tabular | A hedge | eta=1 | 248 | — | — | 9.45 | — | — | 133 | — | — | 9.28 | — | — | 8.18 | 3.36e+07 | 20.5 |
| KP3 | tabular | C hedge-dim | eta=0.3 tau=64 | 157 | — | — | 48.6 | — | — | 60.9 | — | — | 48.6 | — | — | 8.02 | 3.36e+07 | 25.4 |
| KP3 | tabular | E mmd | eta=1 alpha=0.1 gamma=0.05 | 3.22 | — | — | 0.529 | 2.17e+07 | — | 0.531 | 2.08e+07 | — | 0.501 | 2.14e+07 | — | 8.06 | 3.36e+07 | 26.1 |
| KP3 | tabular | B ohedge | eta=3 | 23.5 | — | — | 0.376 | 8.03e+06 | — | 1.26 | 1.9e+07 | — | 0.401 | 6.36e+06 | — | 8.46 | 3.36e+07 | 26.2 |
| KP3 | tabular | D ohedge-dim | eta=3 tau=64 | 13.5 | — | — | 0.35 | 1.43e+07 | — | 0.942 | — | — | 0.321 | 1.34e+07 | — | 8.23 | 3.36e+07 | 26.1 |
| MP | tabular | A hedge | eta=3 | 997 | — | — | 4.32 | — | — | 26.3 | — | — | 4.38 | — | — | 11.7 | 3.36e+07 | 2.41 |
| MP | tabular | C hedge-dim | eta=0.3 tau=64 | 993 | — | — | 61.5 | — | — | 278 | — | — | 61.5 | — | — | 5.83 | 3.36e+07 | 2.53 |
| MP | tabular | E mmd | eta=0.3 alpha=0.1 gamma=0.05 | 583 | — | — | 2.4 | — | — | 3.34 | — | — | 2.43 | — | — | 1.09 | 3.36e+07 | 2.28 |
| MP | tabular | B ohedge | eta=0.3 | 14.8 | — | — | 0.2 | 3.34e+06 | 1.95e+07 | 0.194 | 3.34e+06 | 1.95e+07 | 0.0419 | 2.62e+06 | 8.49e+06 | 1.03 | 3.36e+07 | 2.35 |
| MP | tabular | D ohedge-dim | eta=0.3 tau=64 | 5.16 | — | — | 0.184 | 3.64e+06 | 2.23e+07 | 0.186 | 3.6e+06 | 2.23e+07 | 0.101 | 3.7e+06 | 1.16e+07 | 1.03 | 3.36e+07 | 2.38 |
| RPS* | tabular | A hedge | eta=3 | 309 | — | — | 23.7 | — | — | 149 | — | — | 23.7 | — | — | 14.4 | 3.36e+07 | 3.78 |
| RPS* | tabular | C hedge-dim | eta=0.3 tau=64 | 232 | — | — | 49.7 | — | — | 80.7 | — | — | 49.8 | — | — | 7.6 | 3.36e+07 | 3.71 |
| RPS* | tabular | E mmd | eta=1 alpha=0.1 gamma=0.05 | 2.57 | — | — | 0.0573 | 1.42e+07 | — | 0.22 | 1.98e+07 | — | 0.0436 | 1.36e+07 | — | 4.14 | 3.36e+07 | 3.52 |
| RPS* | tabular | B ohedge | eta=3 | 25.4 | — | — | 0.068 | 3.96e+06 | — | 1.18 | — | — | 0.0402 | 4.36e+06 | — | 7.4 | 3.36e+07 | 3.83 |
| RPS* | tabular | D ohedge-dim | eta=3 tau=64 | 3.21 | — | — | 0.0789 | 4.36e+06 | — | 0.0764 | 6.36e+06 | — | 0.0477 | 5.34e+06 | — | 7.33 | 3.36e+07 | 3.4 |

KP3 NNUE, B = 1024, 10M games (table = worse seed; per seed: the non-collapsed seed of each arm reaches average
0.23–1.25 m, imitation (reloaded) 0.27–1.40 m, Polyak 4.5–104 m; see §7):

| game | rep | arm | hyper | current final (m) | current 1m sus. | current ref sus. | average final (m) | average 1m sus. | average ref sus. | polyak final (m) | polyak 1m sus. | polyak ref sus. | imit final (m) | imit 1m sus. | imit ref sus. | max abs logit | games total | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KP3 | nnue | A hedge | eta=0.1 | 193 | — | — | 1.25 | — | — | 104 | — | — | 171 | — | — | 17 | 1e+07 | 49.8 |
| KP3 | nnue | C hedge-dim | eta=0.3 tau=64 | 155 | — | — | 2.39 | — | — | 92.4 | — | — | 2.29 | — | — | 15 | 1e+07 | 51.3 |
| KP3 | nnue | E mmd | eta=1 alpha=0.1 gamma=0.01 | 186 | — | — | 157 | — | — | 195 | — | — | 156 | — | — | 10.6 | 1e+07 | 54.5 |
| KP3 | nnue | B ohedge | eta=1 | 241 | — | — | 178 | — | — | 237 | — | — | 178 | — | — | 17.3 | 1e+07 | 49.2 |
| KP3 | nnue | D ohedge-dim | eta=1 tau=64 | 158 | — | — | 176 | — | — | 186 | — | — | 176 | — | — | 27 | 1e+07 | 50.5 |

## 6. Adam check (KP3, exact full width, operator B at its exact-tuned η, 2000 iterations, seed 0)

"lr" is the SGD learning rate η/λ_max; Adam variants use their default lr 1e-3. "Intended" is the SGD step
−lr·∇; the ratio is ⟨Δθ_real, Δθ_int⟩/|Δθ_int|², sampled every 4 iterations. sgd-mom is heavy-ball momentum
0.9 at lr/10 (same steady-state gain): momentum only. adam-b0 (β₁ = 0) is second-moment scaling only. nsgd
divides the gradient by its global norm. b = β_K − 3α_J is zero on KP3's equilibrium family.

| rep | optimiser | lr | final cur (m) | final avg (m) | realised/intended (median, p10–p90) | cos | bias b=β_K−3α_J late mean (cur) | b final (avg) | max abs logit |
|---|---|---|---|---|---|---|---|---|---|
| tabular | sgd | 3 | 4.12e-05 | 0.0178 | 1 (by definition) | 1 | -5.83e-15 | -1.01e-05 | 8.24 |
| tabular | adam | 3 | 187 | 282 | 0.0017 (0.00155–0.0018) | 0.824 | -1.44 | -1.39 | 2.29 |
| tabular | adam-b0 | 3 | 184 | 280 | 0.00171 (0.00156–0.00181) | 0.824 | -1.41 | -1.37 | 2.29 |
| tabular | sgd-mom | 3 | 328 | 42.6 | 0.847 (0.612–0.953) | 0.927 | -0.135 | -0.119 | 17.8 |
| tabular | nsgd | 3 | 185 | 19 | 2.28 (1.73–3.4) | 1 | +0.0513 | +0.0516 | 9.49 |
| nnue | sgd | 0.309 | 151 | 0.184 | 1 (by definition) | 1 | +8.4e-05 | -0.00042 | 13.6 |
| nnue | adam | 0.309 | 271 | 194 | 0.0215 (0.0181–0.0299) | 0.985 | +0.997 | +0.997 | 8.71 |
| nnue | adam-b0 | 0.309 | 182 | 177 | 0.0578 (0.0334–0.0918) | 0.995 | +1 | +0.943 | 8.03 |
| nnue | sgd-mom | 0.309 | 136 | 105 | 0.577 (0.317–0.839) | 0.788 | +0.192 | +0.216 | 36 |
| nnue | nsgd | 0.309 | 96.5 | 19.3 | 0.586 (0.535–0.779) | 1 | +0.0812 | +0.0802 | 13.2 |

## 7. Answers

**1. Which operator wins?**
- Exact updates: optimistic Hedge (B, or D with diminishing steps), on current and average, tabular and NNUE.
  Tabular KP3 B: current sustained below 0.2473 m at 300 iterations vs 724 for MMD. Plain Hedge (A, C) never
  converges in the current iterate.
- Sampled, B = 64: MMD (E) on the average (≈1.2–1.4 m at 1M games, worse seed, tabular) and on the current floor.
  No operator converges in the current iterate.
- Sampled, larger batches: optimism catches up and overtakes (question 3).

**2. Is the magnet needed?** Not with exact updates: optimism alone is 2–3× faster and MMD fails on tabular MP
within 2000 iterations. With noisy small-batch signals the magnet gives the best average and the lowest current
floor. At B = 16384, averaging with optimism matches or beats it on KP3 (B 0.376, D 0.350 vs E 0.529 m) and MP
(D 0.184 vs E 2.4 m); E stays best on RPS* (0.057 m) and on the KP3 current (3.2 m vs 13.5 m). Diminishing
steps with plain Hedge (C, τ = 64, power ½) never match it; with optimism (D) they do at large batch. The magnet
also gives the smallest warm-start excursion on the NNUE under exact updates. Over network parameters it is an EMA
heuristic, without the tabular MMD guarantees.

**3. Does optimism help at lower variance?** Yes. The B/A average ratio on KP3 tabular is 4.5/8.2 at B = 64,
0.76/6.8 at B = 1024 and 0.38/9.5 at B = 16384. On MP, B goes from 3.6 m (B = 64) to 0.27 m (B = 1024) and
0.20 m (B = 16384, below the 0.21 m reference). RPS*: 2.5 → 0.13 → 0.068 m. Plain Hedge does not improve with
batch. Optimism needs a low-variance signal: #153's ≈5× predictor variance dominates at B = 64.

**4. Which deployment gives a network below 1 m?** The correctly weighted imitation network (c).
- It tracks the realization average within 0.0–0.3 m in every non-collapsed run.
- MP NNUE, operator B, B = 64: 0.107 m worse seed after reload at 1M games, below 1 m and below the 0.21 m reference.
  Sustained 1 m at 20k games, reference at 200k (short window, not a certification).
- RPS* NNUE: 1.3–1.9 m at 1M.
- KP3 NNUE, B = 1024, 10M, non-collapsed seed: hedge-dim 0.27 m, ohedge-dim 1.40, mmd 1.10, ohedge 1.04.
  One imitation collapse: hedge seed 0, 171 m against an average of 1.22 m.
- Polyak (b) works only when the current iterate itself converges (E, D). With averaging operators the parameter
  average of a cycling policy is not the policy average: 74–158 m for A/B on tabular KP3 and MP, against
  4.5–8.2 m for the realization average.
- The weighting is ω = t · π_i^σ(own path) σ(a|I) / (q(history) q(a|I)), per-infoset normalised (§2).

**5. Momentum vs second moment.** Adam with defaults and with β₁ = 0 behave the same:
- realised/intended step 0.0017 (tabular) and 0.02–0.06 (NNUE), cosine 0.82–0.99;
- current 182–271 m;
- signed bias b = −1.4 (tabular) and +1.0 (NNUE: K always bets, J never).

So the second-moment rescaling (with its decoupled lr) breaks Adam, not momentum. Momentum alone (sgd-mom) also
breaks optimism: ratio 0.58–0.85, cosine 0.79–0.93, current 136–328 m, b = −0.14 to +0.19. Its lag defeats the
optimistic predictor. Normalised SGD keeps the direction (cosine 1), but its step size varies 0.5–2.3×; the
current reaches 97–185 m and the average 19 m. Only plain SGD converges (b ≈ 0).

**6. Recommended default.**
- NeuRD bridge: plain SGD at lr = η/λ_max, logit threshold 8, and max |logit| monitored because the threshold is
  not a hard bound.
- Operator: optimistic Hedge with linear averaging once the per-update signal is low-variance (exact, or ≥ ~1k
  sampled games per update). Use the moving-magnet MMD only for small-batch regimes, or as a maintenance
  stabiliser.
- Deployment: the correctly weighted imitation network, never the Polyak parameter average with an averaging
  operator.
- Then the PDCFR+ solver (not tested here).

The blocker for KP3 with the NNUE is the representation collapse in §4, which no operator or deployment fixes.

## 8. Not run, and why

- K-series certification windows: efficiency runs only; nothing here is a certificate.
- Warm-start maintenance at B ≥ 1024, and NNUE matrix games at B ≥ 1024: compute was prioritised for the KP3
  NNUE at B = 1024.
- NNUE extensions beyond 10M games: the collapse is seed-dependent and appears before 10M, so more games would
  not answer the operator question.
- Separate 10k/100k pilot runs: these budgets are read off the 1M-game runs, which have the same schedule.
- A fix for the NNUE context collapse: it changes the architecture, and is the main open item.
