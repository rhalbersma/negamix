<!-- SPDX-License-Identifier: BSL-1.0 -->
# LP3 consistent GPI: results

Write-up and answer: [`docs/lp3-consistent-gpi.md`](../../docs/lp3-consistent-gpi.md). Full generated tables:
[`tables.md`](tables.md) (`python summarize.py p1 p2`), final-model k-sweep [`final_k.md`](final_k.md)
(`training/lp3_consistent_gpi_eval.py`, raw `final_k_p*.log.gz`). Logs: `p1/*/log.jsonl.gz`, `p2/*/log.jsonl.gz`,
stdout `*.out.gz`, configs `*/config.json`, final models `*/model.pt.gz`. Plans: `p1/plan.txt`, `p2/plan.txt`
(first 4 lines run), `p2/plan2.txt` (the rest; the revision is explained in `p2/plan.txt.note`).

**Labels.** All `p1/` and `p2/` runs are **RL-N**: the existing PVB NNUE from random init, no teacher. The only
privileged computation is the evaluation observer (`four_quadrant_cfr.exploit`), which never reaches the actor,
search or fitter. `sl/` is **SL** (privileged LP / long PDCFR+ fixture targets), diagnostics only.

**Units and gates.** Exploitability is NashConv/2 in tree payoff units (#145/#156). Gates are 0.1 / 0.01 / 0.001,
"sustained" = 32 consecutive evaluations at or below (the repo's `quadrant_matrix.gate` sense). Evaluation runs
every generation (51 evaluations per run), so a 32-window is possible in principle. **No run meets any gate,
first-crossing or sustained, at 0.1.** Nothing here is certified.

**Recipe held fixed (experiment E).** LP3, `--depth-play round`, k = 8, cold start, PDCFR+ C++ retained kernel
(negative regret carried), policy target = realization average, Adam lr 1e-2, 50 fit steps/generation,
128 games/generation, 50 generations (6,400 games), 8-generation replay, seeds 0 and 42. Every arm has the same
games and generations. The per-step arm reproduces experiment E's archived log **bitwise** for all 50 generations
of both seeds (training is untouched by the added evaluation, which uses a private rng).

**Metrics per evaluation** (all on the same frozen generation model, k = 8):
* `zp`: zero-ply P-head;
* `search(step avg)`: #156's search policy (per-step re-solve, average rows);
* `step smp`: per-step re-solve, one sampled iterate per step (what experiment E's actor plays);
* `round avg` / `round smp`: per-round (ReBeL) composition, average / one sampled iterate held per round;
* `deployed`: the arm's own deployed policy (its composition and deployed-policy semantics).

## Phase 1: composition only (V target = iteravg, outcome anchor 0.25, root+internal)

Arm means over seeds 0/42. "late" = mean over the last 10 generations (single final generations are noisy).

| arm | zp final | zp late | deployed final | deployed late | round avg late | best sustained deployed (32-window) | train wall s | NNUE search rows |
|---|---|---|---|---|---|---|---|---|
| per-step, sampled (E, ablation) | 0.295 | 0.308 | 1.262 | 1.278 | 0.375 | 1.59 / 1.59 | 2288 | 4.1e6 |
| per-round, average | 0.428 | 0.338 | 0.734 | 0.603 | 0.603 | 1.02 / 0.78 | 1276 | 2.4e6 |
| per-round, sampled iterate | 0.316 | 0.326 | 0.721 | 0.849 | 0.493 | 1.29 / 1.27 | 1275 | 2.4e6 |

* Generation-0 random network, per-round average deployment: 0.389 / 0.759 (mean 0.574); per-step sampled 1.35.
* At matched train wall (360 s, the fastest arm's total), zp: per-round 0.295–0.298 vs per-step 0.380; at matched
  NNUE rows (1.63e6), zp 0.370 / 0.384 vs 0.369.

## Phase 2: frontier target contract (per-round average composition)

| arm | factor changed (vs row above unless noted) | zp late | deployed late | best sustained deployed | zero-range BR targets/gen |
|---|---|---|---|---|---|
| P1 per-round average | (Phase-1 reference: iteravg, λ_out 0.25) | 0.338 | 0.603 | 1.02 / 0.78 | — |
| round_br0_l25 | value target iteravg → br0 (≡ average-profile backup, see note) | 0.256 | 0.413 | 0.86 / 1.27 | 0 |
| round_br0_l0 (**pre-registered primary**, root+internal) | outcome anchor 0.25 → 0 | 0.454 | 0.542 | 1.01 / 1.18 | 0 |
| round_brall_l0 | br0 → brall (best-response CFV for every type) | 0.364 | 0.429 | 0.92 / 0.83 | (all types) |
| round_br0_l0_root | primary, root-only records | 1.110 | **0.279** | **0.39 / 0.53** | 0 |
| round_brall_l0_root | brall, root-only records | 1.154 | 0.314 | **0.38 / 0.46** | (all types) |
| step_br0_l0 (target alone, per-step composition) | vs P1 per-step: iteravg → br0, λ_out 0 | 0.345 | 1.372 | 1.60 / 1.64 | 1494–2847 |

**Note (recorded plan revision).** Under per-round **average** composition with a cold start, no own type ever has
exactly zero range in a record (the average contains the uniform first iterate), so `br0` is bitwise the plain
average-profile backup there (logged count 0). The planned `round_backup_l0/l25` arms would have duplicated
`round_br0_l0/l25` and were replaced by the `brall` arms before they started. Zero ranges do occur under sampled
iterates (the per-step arm), and inside each search's iterations, where the network is queried.

**Final-model k-sweep** (evaluation only, one final checkpoint per seed, mean of 2 seeds; k chosen post hoc from
{8, 32, 128}, so this is not a training result): per-round average deployment of `round_br0_l0_root` is
0.276 / 0.282 / **0.117** at k = 8 / 32 / 128 (per seed 0.101 and 0.133 at k = 128). Every other arm is ≥ 0.24 at
its best k. Per-step deployment of every final model is 0.50–1.08 at every k. Table: `final_k.md`.

## Matched compute

| axis | per-step arms | per-round arms (root+internal) | per-round root-only |
|---|---|---|---|
| train wall for 6,400 games | 1,980–2,330 s | 1,040–1,300 s | 360–390 s (fewer fitted rows) |
| NNUE search rows for 6,400 games | 4.0–4.2e6 (iteravg), 2.7–2.8e6 (br0) | 2.4e6 (iteravg), 1.63e6 (backup/br) | 1.63e6 |
| searches per game | 4.9 | 1.85 (1 depth-limited + 0.85 full-depth round 2) | 1.85 |

At matched wall time and at matched rows, the root-only per-round arms are best on the deployed metric
(`tables.md`: 0.288 / 0.374 at 360 s, when the root+internal per-round arms are at 0.50–0.76 and per-step at 1.36–1.43).

## SL diagnostics of the target contract (`sl/`, labelled SL)

168 fixtures: the 6 round-1 public states and the 15 round-2 subgame roots, with beliefs from 2 zero-ply
deployments (an experiment-E final network and a random init) and 6 random draws with one zero-range type per
seat. Selections: HiGHS LP vertex, PDCFR+ average (512 iterations) from a cold start and from 2 random starts.
Values in 1/scale units.

| check | mean | max |
|---|---|---|
| contract value, positive-range types: spread across the 4 selections | 3.4e-4 | 0.016 |
| contract value (best response), zero-range types: spread | 0.040 | 0.385 |
| policy-evaluation value of the same profiles, zero-range types: spread | 0.244 | 1.122 |
| LP: best-response minus policy value, zero-range types | 0.433 | 1.692 |

SL fit (fresh PVB NNUE, the loop's value Huber loss, Adam lr 1e-2, 2,000 full-batch steps; 147 train / 21 held-out
fixtures, the held-out set is the last random belief draw):

| seed | train MAE pos / zero | held-out MAE pos / zero | held-out max pos / zero |
|---|---|---|---|
| 0 | 0.010 / 0.009 | 0.074 / 0.100 | 0.34 / 0.34 |
| 42 | 0.011 / 0.012 | 0.075 / 0.101 | 0.38 / 0.44 |

## Not run

* **A Phase-2 RL arm where the zero-range clause is active under per-round composition.** `br0` is vacuous with
  average deployment (above). Records at the iterate beliefs that the search actually queries (where zero ranges
  occur) are not implemented. `brall` is the only RL arm that applies best-response values off the zero-range
  set. The per-round **sampled-iterate** base with Phase-2 targets was not run (one base was fixed in advance:
  average).
* Target semantics alone at the factor level for the per-step composition: only the bundled `step_br0_l0`
  (iteravg → br0 and λ_out → 0 together) was run.
* Training-time k other than 8 (no 16/32/64 bracket in training); k = 32 and 128 appear only in the post-hoc
  final-model evaluation.
* More than 2 seeds, more than 6,400 games, warm starts / regret seeds, gadget or safe re-solving for round 2.
* V-head reference audit (V*, V^P-head) of the new final models; the frontier-error mechanism behind the root-only
  result is inferred from the setup (frontier PBSs = round-2 roots), not measured.
* LD4/LD6/Mia/larger games; native search.
