<!-- SPDX-License-Identifier: BSL-1.0 -->
# S9a: independent exact reproduction of the C5 fixtures (RPS*, KP3, KP13)

Contract: `docs/c5-procedural-frontier.md` §8 (S9a) at `c9ae489`; fixtures F52–F67
(`docs/c5-safe-blueprint-improvement.md` §7) and F68–F80 (`c5-procedural-frontier.md` §10).

**Reproduce.** From `training/`:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python s9a_reproduce.py   # ~75 s
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python -m pytest -q test_s9_reference.py

Outputs: `results/s9/s9a/fixtures.json` (every number, the fixture table, `equilibria` (F-EQ),
`vertex_robustness` (F-VR) and `c5_vector_run`, the blueprint-dependent parts rerun on C5's equilibrium vector) and
`results/s9/s9a/strategies.npz` / `strategies_c5_vector.npz` (blueprints, candidates and deployed strategies as
behaviour arrays or realizations, for our vector and for C5's).

## 1. Independence and conventions

* **No C5 code** is imported, loaded or copied. `c5_proc.py` / `c5_safe.py` were read for definitions only
  (blueprint recipe, seeds, frontier keys and types, instance list, the AB game, the mixture counterexample).
  The C5 `*_out.txt` numbers are comparison targets.
* **C5's equilibrium vectors as data.** `results/s9/s9a/c5-equilibrium/c5_equilibrium.json` (C5's minimax
  realization vectors at `c9ae489`, both players, KP3 / KP13 / RPS*) is read as data by
  `s9_blueprints.c5_equilibrium_realization` (hex-exact). Its provenance script `extract_c5_equilibrium.py` is the only
  script that runs C5 code; no S9 module or test imports or runs it. The mapper is ours: C5 key (player, card,
  history) ↔ our group ({'': 0, 'c': 1, 'b': 2, 'cb': 3}[history], card), ('row',) / ('col',) for RPS*, with C5
  sequence (infoset, action) ↔ our `seq_of`; it asserts seats, action counts, parent sequences, a bijection, our
  sequence-form constraints (1e-12), value_p0 under **our** payoff matrix (the normalization check) and C5's
  recorded behaviour (zero-reach rule: uniform at parent reach ≤ 1e-14, identical to ours).
* **Games** are the repository's own trees: `four_quadrant_cfr.materialized('perturbed' | 'kuhn' | 'kuhn13')`
  (RPS* = `perturbed`, payoffs in [0, 1]; Kuhn in chips; KP13 uses the repository's normalized deal vector).
  Local trees in the same representation (`generic_neural_tree.compile_tree`): RPS+ (Brown et al. 2018), the
  GiftGame (C5 part 3), the AB game (c5_proc E) and the two-level mixture counterexample (c5_proc B).
* **Oracles**: `s9_sequence.SequenceForm` (sequence form, exact BR with counterfactual values q and infoset
  values V), `s9_lp` (HiGHS programs), `s9_augmented_lp` (the augmented game). Every candidate is scored by our
  exact BR **and** by `generic_neural_tree.best_responses`: worst disagreement 2.8e-16 over 1418 profiles (parts 2 and 4).
* E_s = BR_o(σ_s), the rival's best-response value against searcher s (s's exploitability term).
  NashConv = E_0 + E_1. ΔE < 0 is an improvement.
* **Tolerances.** C5 prints 4 decimals, so comparisons to C5 use 5e-5 (half a printed unit). Our internal LP
  identities use 1e-9; exact traversals and the ledger use 1e-12.

## 2. Formulations

**Sequence form.** r[0] = 1, Σ_{a} r[(I, a)] = r[parent(I)], r ≥ 0. Payoff A (P0 units, chance-weighted);
g_o(r_s) = M_o r_s with M_0 = A, M_1 = −Aᵀ.

**Opponent dual** (all programs). One free variable z_k per rival information set k:
z_k ≥ g_σ(r) + Σ_{j child of σ} z_j for every σ ∈ k; BR_o(r) = min_z g_∅(r) + Σ_{root j} z_j.

| Program (`s9_lp`) | Variables / constraints | Objective |
|---|---|---|
| `minimax(p)` | r_p, z | min BR_o |
| `min_br(free, fixed)` (joint / absolute) | r free on `free`, fixed elsewhere | min BR_o |
| `resolve(K, 'feasible')` | + q^K_σ(r, z) ≤ cap_σ at the rival's root sequences of K; cap = exact incumbent CBV restricted to K | 0 (arbitrary point) |
| `resolve(K, 'best')` | same (a list of regions: their product, coordinated) | min BR_o |
| `resolve(K, 'maxmargin')` | q^K_σ + t·π_{−o}(σ) ≤ cap_σ, π_{−o} = chance × searcher entry reach | max t |
| `resolve(K, 'unsafe')` | no caps | min Σ_σ x_o^bp(σ) q^K_σ |
| `gifts(split)` (Reach-Maxmargin) | cap_σ + Σ_{ancestors (I′,a′)} max(0, max_{a∈A_z(I′)} q(I′,a) − q(I′,a′)), A_z = actions whose subtree meets no re-solved region; split by entry mass | as Maxmargin |
| `Frontier.solve(cont, W)` | prefix free; own continuation tied (r[σ] = b·r[parent]); rival leaf ℓ_J ≥ ⟨τ, g⟩ per witness τ ∈ W(J) | min BR (restricted) |
| `Frontier.solve(own=P)` | own continuation r_J = Σ_k λ_k π_k, Σλ = r[J.par] | min BR (exact or restricted rival) |
| `Frontier.best_in_face` | restricted value ≤ OPT + 1e-9, exact-rival dual added | min **true** BR over the optimal face |

Frontier types are (own parent sequence, frontier public key, **private channel**) (§1a erratum, F73).

**Augmented game** (`s9_augmented_lp.Augmented`, §1a). The original prefix is copied; at each frontier history h the
continuation is replaced by the searcher's node ('F', s, J_s) choosing k ∈ P(J_s), then the rival's node
('F', o, J_o) choosing j ∈ W(J_o) (the key excludes k), then the terminal v(h; k, j) (continuation value under
(π_k, τ_j), chance enumerated, cached). Nodes with one option are omitted. The result is a compiled repository tree,
so `compile_tree` asserts perfect recall and `SequenceForm` + `minimax` give V_R*. **Deployment** (§2a): realization
prefix × Σ_k λ_k r_k per type, behaviour = realization / parent realization (= the realization-weighted posterior);
zero-reach rows are completed with the blueprint (recorded).

**Cross-checks of V_R*** (all ≤ 6e-16): V_R* = −min_y BR_s(y) (duality); V_R* = the direct restricted LP
(`Frontier.solve(own=P, W)`), a different formulation; with searcher portfolio {bp}, augmented V_R* = the
restricted-frontier LP; with complete witnesses, V_R* = V_P*.

**Ledger** (§1c), evaluated at the LP solution x* with exact U = E:
U − V* = [U − E] + [E − R] + [R − V_R*] − [V_P* − V_R*] + [V_P* − V*], each term from independently computed
quantities (E: exact BR of the deployed strategy in the original game; R: restricted BR in the augmented game).

**API for S9b**: `augmented_lp(sf, F, splans, oplans) -> AugmentedSolution(V_R, x, y, aug)`,
`exact_E(sf, s, policy)`, `deploy(sf, F, prefix, lam, portfolio, completion)`, `deploy_solution(sol, plans, bp)`,
`restricted_R(aug, x)`, `ledger(...)`, `bias_portfolio`, `single_witnesses`, `complete_witnesses`,
`s9_blueprints.profile(sf, eps, seed)`.

**Blueprints** (`s9_blueprints.py`, our reimplementation of C5's recipe): rng = default_rng(seed); P0 then P1;
per information set in increasing repository row, b = (1 − ε)·eq + ε·Dirichlet(1); eq = our minimax LP vertex,
uniform below zero reach; ε ∈ {1, 0.3, 0.03}; seeds: part 2 0–19 (weak = uniform), part 4 and c5_proc 100 + seed.

## 3. Fixture table

Status counts: **reproduced 276, resolved (C5 vector) 28, documented (tie-dependent counter) 1, finding 2, out of
scope 12** (every row in `fixtures.json`). Rows added since the first S9a run: 10 for c5_proc D, 9 for F-EQ, 1 for
F-VR, 12 for F60 (CG witnesses are best responses; counts differ from C5 only under ties) and 2 for the F57
regression. Of the original 31 findings, 29 were F-eq. With C5's equilibrium vector (§4a), 28 of them reproduce
within 5e-5 and are labelled **resolved (C5 vector)**, with the original finding text kept in the row's note. The
29th, the KP13 moderate CG witness count, is **documented (tie-dependent counter)** (§4). The two remaining
findings are F57's per-region rows (unchanged under either vector), which concern C5's composition, not ours. Every row also records `ours_c5`, `diff_c5` and
`status_c5` (the value with C5's vector).

| ID | Fixture | Target (C5) | Ours | Tol | Status |
|---|---|---|---|---|---|
| F52 | RPS* / RPS+ equilibria (1/7, 3/7, 3/7), (0.4, 0.4, 0.2) | exact | max error 5.6e-17 | 1e-9 | reproduced |
| F52 | single-valued leaves constant (spread) | 0 | 5.6e-17 / 2.2e-16 | 1e-12 | reproduced |
| F52 | pure-R vertex exploitability RPS* / RPS+ | 0.5 / 1.0 | 0.5 / 1.0 | 1e-12 | reproduced |
| F53 | multi-valued recovers equilibria (exploitability) | 0 | 0 / 1.1e-16 | 1e-9 | reproduced |
| F53 | CG: 2 additions; RPS* 0.167 → 0.179 → 0; RPS+ 1 → 0.8 → 0 | as stated | 1/6, 5/28, 0; 1, 0.8, 0 | 1e-9 | reproduced |
| F54 | Resolve / Maxmargin / best / joint ΔE ≤ 0, every instance (KP3, KP13, all qualities, 1 and 2 regions) | all | 164/164 | 1e-9 | reproduced |
| F54–57 | part 2 mean/worst ΔE, both regions (40 numbers) | c5_safe_out | 36 equal; KP13 Unsafe 4/4 equal with C5's vector | 5e-5 | reproduced; 4 resolved (C5 vector) |
| F55 | Unsafe worsens strong KP3, worst | +0.1572 | +0.157175 | 5e-5 | reproduced |
| F56 | Maxmargin t* = 0 | 164/164 | 164/164 | 1e-9 | reproduced |
| F57 | joint ≤ best inside Resolve ≤ Resolve, every instance | all | per-region best (C5's composition) holds on 151/164; fails on KP13 moderate 12/20, strong 1/20 | 1e-9 | **finding F57** |
| F57 | same with the regions coordinated (ours) | — | 164/164 | 1e-9 | reproduced |
| F57 | regression, minimal instance (KP13 moderate, both regions, seed 0), both vectors: joint ≤ coordinated best ≤ Resolve < per-region composition | — | −0.161159 ≤ −0.148348 ≤ −0.126801 < −0.122680 under both vectors | 1e-9 | reproduced (`F57RegressionTest`) |
| F58 | gift splitting violations split / unsplit / joint; mean ΔE | 0/2/0; −0.0481, −0.0509, −0.0612 | 0/2/0; −0.048124, −0.050936, −0.061212 | 5e-5 | reproduced |
| F59 | single-valued worse than blueprint, KP3 1/5/6, KP13 0/3/6 of 6 | as stated | same; and the **best** point of the single-valued optimal face is worse in the same counts | exact | reproduced |
| F59–61 | part 4 NC_bp and mean ΔNC (8 methods × 6 game-qualities) | c5_safe_out | KP3: 27/27 equal; KP13 weak: 9/9 except single_eq; with C5's vector all 27 KP13 equal | 5e-5 | reproduced; 19 resolved (C5 vector) |
| F60 | exact / CG / own portfolio never worse | 18/18 per row | 18/18 per row | 1e-9 | reproduced |
| F60 | CG = exact | 0 | ≤ 2.2e-16 | 1e-9 | reproduced |
| F60 | CG (rounds, witnesses added), erratum counts | KP3 e.g. strong (2,6),(2,3)…; KP13 weak (3,44),(2,13),(3,43),… | identical for KP3 and KP13 weak; with C5's vector KP13 strong identical, KP13 moderate (3,**32**) vs (3,33) at seed 100 s=0 | exact | strong resolved (C5 vector); moderate **documented (tie-dependent counter)** |
| F60 | CG witnesses are rival best responses at their iteration; counts differ from C5 only in runs with a tied rival BR | — | value error ≤ 1.4e-16; 6/6 games × qualities, under both vectors | 1e-12 | reproduced |
| F61 | equilibrium continuation + exact rival = full depth | 0 | ≤ 6.2e-16 | 1e-9 | reproduced |
| F62–F64 | Leduc portfolio, anytime rules, nested re-solving | — | — | — | out of scope (Leduc) |
| F65–F67 | closure, selective rules, stagnation / PI / VOI | — | — | — | out of scope (abstract or Leduc fixtures) |
| F68 | rival frontier key excludes k; perfect recall | — | KP3 s=0/1, KP13 s=0: yes; `compile_tree` asserts | exact | reproduced |
| F69 | PDCFR+ parity | — | — | — | S9b |
| F70 | ledger closes (12 instances) | 1e-12 | ≤ 5.6e-17; no sign flip | 1e-12 | reproduced |
| F70 | KP13 s=0 strong {bp}: missing > 0.1, restricted error < 1e-9 | > 0.1, < 1e-9 | 0.103769 (also the minimum over the optimal face), 0 | — | reproduced |
| F71 | counterexample: mixture / realization-weighted / naive | 0.750 / 0.750 / 0.500 (shared: 0.700 / 0.700 / 0.500) | identical; §2a formula = deployment to 0 | exact | reproduced |
| F71 | realization weighting = mixture value, 20 rivals | ≤ 1e-12 (Leduc) | KP3 1.1e-16, KP13 6.9e-17 | 1e-12 | reproduced (Kuhn instead of Leduc) |
| F72 | zero-reach completion: E invariant, completion recorded | invariant | spread 0 over 4 completions (1 zero-reach row) | 1e-12 | reproduced |
| F73 | types contain the private state | — | KP3 s=0: 6 rival types (2 without), KP13 s=0: 26 (2 without) | exact | reproduced |
| F74–F77 | inexact CG, warm starts, schedules, rule (B) in the loop | — | — | — | S9b / S9c |
| F78 | double oracle with pricing ends at E = V* (KP13); ρ ≥ 0 | E = V* | LP double oracle: |E − V*| 1.4e-16 (ε 0.3), 4.2e-17 (ε 0.03); min ρ −6.9e-18 | 1e-9 | reproduced |
| F79 | AB: E_bp 1, static 0.9 (1 plan), pricing 0 (2 plans) | as stated | identical | exact | reproduced |
| F80 | Leduc both-player generation | — | — | — | out of scope (Leduc) |
| A | KP13 V_R* {bp}, s=0 ε 0.03 / s=1 ε 0.3 | 0.0543 / −0.0879 | ours 0.054355 / −0.086275; C5 vector 0.054313 / −0.087881 | 5e-5 | resolved (C5 vector) |
| C/D | KP13 E_bp ε 0.3, fixed-continuation optimum ε 0.03 | 0.1302, 0.0679 | ours 0.130146, 0.066963; C5 vector 0.130227, 0.067865 | 5e-5 | resolved (C5 vector) |
| D | C5's iterative E_inc ≥ the exact LP bound of each method class (none, none+bias, all, pricing, static; ε 0.3, 0.03) | 10 rows | holds 10/10 under both vectors; with C5's vector `none` is tight (0.087881 vs 0.08788) | 5e-6 | reproduced |
| F-EQ | both equilibrium vectors guarantee the value; NashConv of all four pairs; LP vertex | ≤ 1e-12 | ≤ 7.9e-16 (ours and repo BR); both are basic solutions and extreme points of the maximin set | 1e-12 | reproduced (§4a) |
| F-VR | vertex robustness: must-agree quantities and invariants under both vectors | 0 failures | 861 checks, 0 failures; 4 qualitative flips (§4b) | 1e-9 / 1e-12 | reproduced (§4b) |

### c5_proc A: restricted optima and the ledger (LP solution x*, U = E)

| Instance | W | E_bp | V_R* | V_P* | V* | E(x*) | R(x*) | [R−V_R*] | [E−R] missing | [V_P*−V_R*] | [V_P*−V*] | closure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RPS* s=0 ε 0.3 | {bp} | −0.443964 | −0.535212 | −0.500000 | −0.500000 | 0.000000 | −0.535212 | 0 | 0.535212 | 0.035212 | 0 | 0 |
| RPS* s=0 ε 0.3 | complete | −0.443964 | −0.500000 | −0.500000 | −0.500000 | −0.500000 | −0.500000 | 0 | 0 | 0 | 0 | 0 |
| KP3 s=0 ε 0.03 | {bp} | 0.066993 | 0.036669 | 0.055574 | 0.055556 | 0.454573 | 0.036669 | 0 | 0.417904 | 0.018905 | 0.000018 | 0 |
| KP3 s=0 ε 0.03 | complete | 0.066993 | 0.055574 | 0.055574 | 0.055556 | 0.055574 | 0.055574 | 5.6e-17 | 0 | 0 | 0.000018 | 0 |
| KP3 s=0 ε 0.3 | {bp} | 0.161742 | −0.148290 | 0.055752 | 0.055556 | 0.500000 | −0.148290 | 0 | 0.648290 | 0.204042 | 0.000197 | 5.6e-17 |
| KP3 s=0 ε 0.3 | complete | 0.161742 | 0.055752 | 0.055752 | 0.055556 | 0.055752 | 0.055752 | 0 | −8e-17 | −8e-17 | 0.000197 | 0 |
| KP3 s=1 ε 0.03 | {bp} | −0.032328 | −0.061489 | −0.055556 | −0.055556 | 0.060675 | −0.061489 | 0 | 0.122164 | 0.005934 | 0 | 0 |
| KP3 s=1 ε 0.03 | complete | −0.032328 | −0.055556 | −0.055556 | −0.055556 | −0.055556 | −0.055556 | 0 | 0 | 0 | 0 | 0 |
| KP13 s=0 ε 0.03 | {bp} | 0.071081 | 0.054355 | 0.064213 | 0.064103 | 0.158124 | 0.054355 | 0 | 0.103769 | 0.009858 | 0.000111 | 0 |
| KP13 s=0 ε 0.03 | complete | 0.071081 | 0.064213 | 0.064213 | 0.064103 | 0.064213 | 0.064213 | −2.8e-17 | 0 | 0 | 0.000111 | 0 |
| KP13 s=1 ε 0.3 | {bp} | 0.049181 | −0.086275 | −0.064103 | −0.064103 | 0.024930 | −0.086275 | 1.4e-17 | 0.111205 | 0.022172 | 0 | 0 |
| KP13 s=1 ε 0.3 | complete | 0.049181 | −0.064103 | −0.064103 | −0.064103 | −0.064103 | −0.064103 | 4.6e-16 | 0 | 0 | 0 | 0 |

C5 targets (4 decimals): V_R* {bp} −0.5352, 0.0367, −0.1483, −0.0615, 0.0543, −0.0879; complete −0.5000, 0.0556,
0.0558, −0.0556, 0.0642, −0.0641; E_bp −0.4440, 0.0670, 0.1617, −0.0323, 0.0711, 0.0492. All RPS* and KP3 values
agree; so do C5's ledger terms for RPS* and KP3 at its PDCFR+ average (e.g. KP3 s=0 ε 0.03 {bp}: E 0.4546, missing
0.4179, optimism 0.0189, portfolio 1.83e-05). KP13: V*, V_P* and V_R* complete agree; V_R* {bp} (0.054355 vs
0.0543; −0.086275 vs −0.0879) is F-eq. Terms within 1e-16 of zero are rounding, not sign flips (threshold −1e-9).

With C5's equilibrium vector (§4a) the KP13 rows become (LP solution x*):

| Instance | W | E_bp | V_R* | V_P* | E(x*) | [E−R] missing | [V_P*−V_R*] | [V_P*−V*] | closure |
|---|---|---|---|---|---|---|---|---|---|
| KP13 s=0 ε 0.03 | {bp} | 0.071100 | 0.054313 | 0.064205 | 0.158441 | 0.104128 | 0.009892 | 0.000102 | 0 |
| KP13 s=0 ε 0.03 | complete | 0.071100 | 0.064205 | 0.064205 | 0.064205 | 0 | 0 | 0.000102 | 0 |
| KP13 s=1 ε 0.3 | {bp} | 0.049181 | −0.087881 | −0.064103 | 0.024930 | 0.112812 | 0.023779 | 0 | 0 |
| KP13 s=1 ε 0.3 | complete | 0.049181 | −0.064103 | −0.064103 | −0.064103 | 0 | 0 | 0 | 0 |

These equal C5's targets and also C5's KP13 ledger lines at its PDCFR+ average (E 0.1584, missing 0.1041, optimism
0.0099, portfolio 1.02e-04; E 0.0250, missing 0.1129, optimism 0.0238).

### c5_safe part 4, KP3 (NC_bp and mean ΔNC over seeds 100–102; all equal to c5_safe_out to 4 decimals)

| Quality | NC_bp | single | single_eq | bias | cg | exact | own portfolio | exact_eq | full | single worse | face-best worse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| weak | 1.1634 | −0.5797 | −0.7189 | −0.8531 | −1.0635 | −1.0635 | −1.1312 | −1.1634 | −1.1634 | 1/6 | 1/6 |
| moderate | 0.2946 | +0.2923 | +0.1499 | −0.2248 | −0.2358 | −0.2358 | −0.2922 | −0.2946 | −0.2946 | 5/6 | 5/6 |
| strong | 0.0302 | +0.4192 | +0.4143 | −0.0224 | −0.0231 | −0.0231 | −0.0300 | −0.0302 | −0.0302 | 6/6 | 6/6 |

KP13 (ours; C5 in brackets where it differs): weak 0.6744, single_eq −0.6087 [−0.6103], others equal;
moderate NC_bp 0.1839 [0.1866], single +0.0109 [+0.0028], exact −0.1577 [−0.1584], own portfolio −0.1826
[−0.1852], single worse 3/6 [3/6]; strong NC_bp 0.0173 [0.0176], single +0.1432 [+0.1607], bias +0.0143
[+0.0151], exact −0.0144 [−0.0137], own portfolio −0.0171 [−0.0174], single worse 6/6 [6/6].
With C5's vector every KP13 number equals c5_safe_out to 4 decimals: weak single_eq −0.6103; moderate NC_bp 0.1866,
single +0.0028, single_eq −0.1225, bias −0.1335, cg = exact −0.1584, own −0.1852, exact_eq = full −0.1866; strong
NC_bp 0.0176, single +0.1607, single_eq +0.0465, bias +0.0151, cg = exact −0.0137, own −0.0174, exact_eq = full
−0.0176; single worse 0/3/6 under both vectors.

### c5_safe part 2, both regions (mean/worst ΔE; Maxmargin t* = 0 in 20/20 everywhere)

| Row | Unsafe | Resolve | Maxmargin | best in Resolve (per region) | best in Resolve (coordinated, ours) | joint |
|---|---|---|---|---|---|---|
| KP3 moderate | −0.0334/+0.0718 | −0.0307/+0.0000 | −0.0881/−0.0316 | −0.1079/−0.0185 | −0.1523/−0.0458 | −0.1556/−0.0458 |
| KP3 strong | +0.1085/+0.1572 | −0.0013/+0.0000 | −0.0070/−0.0032 | −0.0110/−0.0028 | −0.0134/−0.0046 | −0.0138/−0.0046 |
| KP13 moderate | −0.0790/−0.0159 [C5 −0.0696/−0.0081; C5 vector −0.0696/−0.0081] | −0.1134/−0.0646 | −0.0921/−0.0507 | −0.1133/−0.0640 | −0.1421/−0.0921 | −0.1569/−0.0921 |
| KP13 strong | +0.0476/+0.0744 [C5 +0.0566/+0.1155; C5 vector +0.0566/+0.1155] | −0.0070/−0.0038 | −0.0060/−0.0037 | −0.0097/−0.0068 | −0.0106/−0.0074 | −0.0120/−0.0080 |

### c5_proc C/D (LP side, KP13 s=0)

| ε | vector | E_bp | fixed-continuation optimum | bias-portfolio LP | E* | LP double oracle: none / none+bias / pricing = static (all) |
|---|---|---|---|---|---|---|
| 0.3 | ours | 0.130146 [0.1302] | 0.086275 | 0.064871 [0.0649] (99%) | 0.064103 | 66% / 99% / **100%** (14 plans, 43 witnesses, 3 rounds; all 14) |
| 0.3 | C5 | 0.130227 | 0.087881 | 0.064913 (99%) | 0.064103 | 64% / 99% / **100%** (16 plans, 36 witnesses, 4 rounds; all 18) |
| 0.03 | ours | 0.071081 [0.0711] | 0.066963 [0.0679] | 0.064213 [0.0642] (98%) | 0.064103 | 59% / 98% / **100%** (17 plans, 37 witnesses, 5 rounds; all 18) |
| 0.03 | C5 | 0.071100 | 0.067865 | 0.064205 (99%) | 0.064103 | 46% / 99% / **100%** (17 plans, 37 witnesses, 4 rounds; all 18) |

C5's part D (PDCFR+ loop, 5 decimals), ε 0.3 / 0.03: none 0.08788 / 0.06788, none+bias 0.06505 / 0.06431,
all = pricing = static 0.06411 / 0.06410, pricing plans added 16 / 16. Each is ≥ the exact LP bound of its method
class (fixed-continuation optimum, bias-portfolio LP, V*), and with C5's vector `none` attains it (0.087881). The
static relevance set is C5's (searcher types reached by the blueprint whose frontier key carries rival realization
under the rival blueprint prefix with its exact BR continuation): all 13 searcher types on KP13, so static =
pricing, as in C5. Plans added, witnesses and rounds are LP-double-oracle work counters, not C5's loop counters.
The CFR-based C/D rows (budgets, schedules, warm starts) are S9b/S9c.

## 4. Findings (disagreements with the Python reference)

**F-eq — resolved (C5 vector): underdetermined blueprint definition.** With C5's equilibrium vector read as data
(§1, §4a), 28 of the 29 F-eq rows reproduce: 27 numbers within 5e-5 (each rounds to C5's printed 4-decimal value;
largest |diff| 4.9e-5) and the KP13 strong CG tuples exactly. The 29th is the F60 work counter below. The original finding text follows, unchanged.

**F-eq (original): the KP13 blueprints with ε < 1 are not uniquely defined.** *Instance:* KP13, ε = 0.3, seeds 100–102:
NC_bp ours 0.183928, C5 0.1866 (and 29 dependent rows: KP13 ε < 1 part 4, KP13 Unsafe in part 2, KP13 V_R* {bp},
c5_proc C/D, and the single_eq rows that use the equilibrium continuation).
*Diagnosis:* KP13 player 0 has a continuum of equilibria; the recipe mixes "the" equilibrium with noise, and C5's is
whichever vertex its LP returns. Our LP returns another vertex (both have NashConv ≤ 8e-17). Evidence that this is
the only cause: (i) the noise stream is right — every ε = 1 row matches, and KP3, whose equilibrium vertex
coincides with C5's, matches everywhere; (ii) every KP13 number that depends only on player 1's blueprint matches
(E_bp for s = 1; Resolve, Maxmargin, best and joint in part 2); (iii) every exact optimum that does not depend on
the blueprint matches (V*, the full-depth rows). The equilibrium vertex is an LP artifact, so the independence rule
leaves no way to reproduce it; we did not tune ours. *Consequence:* treat KP13 ε < 1 blueprints as "same recipe,
different equilibrium"; all invariants (F59–F61, ledger, safety) hold on ours.

**F60 CG witness count, KP13 moderate: documented (tie-dependent counter), no longer a finding.** *Instance:*
KP13 ε 0.3, seed 100, s = 0, C5's vector: 3 CG iterations and **32** witnesses added, where C5 prints (3, 33). The
other five tuples of the row match, and with C5's vector KP13 strong matches all six. *Diagnosis:* the rival's
best response is tied at **2, 1 and 4** rival information sets in iterations 0, 1 and 2 (`part4/.../cg_ties`). So
the pure plan added per type depends on tie-breaking (ours: the first maximal action) and on which optimal LP point
the restricted solve returns; a different choice can add one more or one fewer distinct plan. **Witness counts are
implementation-dependent under ties.** Neither the tests nor the fixture status require C5's counts any more. They
assert what does not depend on ties:
* the CG value equals the exact multi-valued value (≤ 1.3e-16);
* every witness comes from a rival best response at its iteration: the BR plan's value equals the BR value,
  ≤ 1.4e-16 (`cg_br_err`);
* a count may differ from C5's only in a run where the rival BR was tied. This holds for every game, quality and
  vector; a differing count in an untied run would fail.

The counts themselves are recorded (`part4/*/cg`, `cg_ties`, and `differing_runs` on the row). We did not change
our tie-breaking. The original row text ("finding F-eq; still disagrees with C5's equilibrium vector") is kept in
the note.

**F57: "joint ≤ best inside Resolve ≤ Resolve on every instance" fails for C5's per-region composition.**
*Instance:* KP13 moderate, both regions, seed 0: Resolve ΔE −0.126801, per-region best inside Resolve −0.122680,
joint −0.161159. Our method values equal C5's per instance (Resolve, best and joint do not involve player 0's
blueprint), and C5's own printed means show it (best −0.1133 > Resolve −0.1134 on KP13 moderate). Counts: KP13
moderate 12/20, strong 1/20 (KP3 none). *Diagnosis:* each region's "best point" minimizes the full BR with the
**other region at the blueprint**; the composition of two independently best points is not the best point of the
product Resolve set, and can lie above an arbitrary feasible combination. With the regions optimized jointly inside
the product of their Resolve sets (`resolve_regions(..., 'best_joint')`), joint ≤ best ≤ min(Resolve, per-region
best) holds on all 164 instances. The ordering claim of F57 holds for the coordinated definition only.

*Permanent regression (why the trunk constraint is joint).* `s9a_reproduce.f57_regression(eq)` and
`F57RegressionTest` recompute the minimal instance under both equilibrium vectors (identical numbers: these methods
depend only on player 1's blueprint). They assert:
* joint −0.161159 ≤ jointly optimized best inside Resolve −0.148348 ≤ Resolve −0.126801;
* C5's per-region composition −0.122680 is **strictly worse** than Resolve;
* joint beats Resolve by 0.034358.

Optimizing each region against the blueprint in the other and then composing them can lose even to an arbitrary
Resolve point; a constraint on the joint trunk, optimized jointly, cannot. This is a finding about C5's per-region
composition, not a defect in S9's methods.

**Not a disagreement, but a limit of the Kuhn substitute for F71:** Kuhn continuations have one own decision level
below the frontier, so naive per-infoset averaging coincides with realization weighting there (error 1e-16). The
discriminating cases are the two-level counterexamples (0.75 vs 0.50, 0.70 vs 0.50), reproduced exactly; the
Leduc row is out of scope.

**Selection dependence (control, ours).** Several C5 rows are LP-vertex selections (single-valued, Resolve,
Maxmargin, Unsafe, bias). Our vertices coincide with C5's on every row checked; to make the F59 conclusion
selection-independent we also computed the **best** point of the single-valued optimal face: it is worse than the
blueprint in exactly the same counts (KP3 1/5/6, KP13 0/3/6 of 6), and for F70 the missing gap is > 0.1 on the
whole optimal face.

## 4a. F-EQ: the two equilibrium vectors, verified independently

`s9a_reproduce.equilibria()`; both checks use our exact BR **and** `generic_neural_tree.best_responses`.

* **Value guarantee.** For RPS*, KP3 and KP13 and both players, each vector alone guarantees the game value:
  |BR_o(σ_p) − value| ≤ 6.2e-16 (largest: C5's KP13 P0). Our LP value equals C5's value_p0 (KP13 −0.0641025641,
  difference 2.9e-16 between our two LPs).
* **NashConv** of the pairs (ours, ours), (C5, C5), (ours P0, C5 P1), (C5 P0, ours P1): ≤ 7.9e-16 in every game,
  under both evaluators.
* **Vertices.** Every vector is a basic solution of the minimax LP in (r, z = V(r)) (active-constraint rank 79/79 on
  KP13, 19/19 on KP3, 5/5 on RPS*) and an **extreme point of the maximin set** Q_p = {r : BR_o(r) ≤ v} (minimal
  face dimension 0, `s9_lp.maximin_face`).
* **Where they differ.** RPS* and KP3: identical vectors (KP3 is therefore an exact control). KP13 player 1:
  identical, although its maximin set is not a point (14 sampled vertices). KP13 player 0 differs at 5 information
  sets, all reached (parent reach 1 under both, except ours 0.9167 at 2:cb):

  | C5 key | ours (check, bet) or (fold, call) | C5 |
  |---|---|---|
  | (0, 2, '') | (0.9167, 0.0833) | (1, 0) |
  | (0, 2, 'cb') | (1, 0) | (0.6667, 0.3333) |
  | (0, 3, 'cb') | (0.3333, 0.6667) | (0.4444, 0.5556) |
  | (0, 4, 'cb') | (0.9167, 0.0833) | (0.8889, 0.1111) |
  | (0, 10, '') | (0.75, 0.25) | (1, 0) |

* **Why C5's −0.0879 lay outside the six-vertex range −0.0863 … −0.0740.** KP13 P0's maximin set is far larger
  than six vertices: 2104 LPs over it (±coordinate and 2000 random objectives) return **1731 distinct extreme
  points** spanning an affine dimension ≥ 16, and neither our vertex nor C5's is among them. Over that sample,
  V_R* {bp} at KP13 s=1 ε 0.3 ranges over **[−0.0965, −0.0662]**; C5's vertex gives −0.087881 (48 sampled vertices
  are lower) and ours −0.086275 (63 lower). C5's vector **is** a vertex: one extreme point of a large face. It is
  identified by the five behaviours above, not by a position in any small list, and a six-vertex enumeration
  cannot bound V_R*.

## 4b. F-VR: vertex robustness (KP13 under both vectors, KP3 as control)

`s9a_reproduce.vertex_robustness()` reruns part 2, part 4, c5_proc A, B, C/D and the structure fixtures with C5's
vector and classifies every quantity (`fixtures.json` → `vertex_robustness`).

**(a) Must agree, or must hold under both: 861 checks, 0 failures.** These cover:
* the game value and V* (c5_proc A, C/D E*);
* full-depth and equilibrium-continuation optima (part 4, all seeds and seats);
* everything that depends only on player 1's blueprint or on exact best responses (part 2 E_bp and ΔE for Resolve,
  Maxmargin, best, coordinated best and joint, all 164 instances; part 4 seat 1 E_bp, exact, CG, own portfolio;
  c5_proc A KP13 s=1 E_bp, V_P*, V_R* complete; C/D pricing and all-plan E = V*);
* KP13 ε = 1 part 4 (no equilibrium; every number except single_eq);
* the structural counts (types, augmented information sets);
* the KP3 control (every number of part 2, part 4, c5_proc A and structure identical, ≤ 1e-12);
* every invariant fixture row, which passes under both vectors: ledger closure ≤ 1e-12, no ledger sign flip,
  exact / CG / own portfolio never worse than the blueprint, own portfolio ≤ fixed continuation, CG = exact,
  F61, F71, F72, F78, the double-oracle reduced costs ≥ 0, and the coordinated F57 ordering 164/164.

**(b) Depends on the blueprint selection: 41 rows, 33 numerically different** (both values in
`vertex_robustness.selection_dependent`; e.g. NC_bp moderate 0.183928 / 0.186645, V_R* {bp} −0.086275 / −0.087881,
fixed-continuation optimum 0.066963 / 0.067865, Unsafe KP13 strong worst +0.0744 / +0.1155).

Qualitative conclusions under both vectors (107 checked): signs of every mean ΔNC, single-valued-worse counts
(KP13 0/3/6), the best-point-of-face counts, the never-worse counts, the c5_proc A orderings
(V_R* {bp} ≤ V_R* complete = V_P*, V* ≤ V_P* ≤ E_bp), every ledger sign, "missing gap > 0.1" (0.103769 / 0.104128),
the C/D improvement ranking, and the F57 per-region counts (KP13 moderate 8/20, strong 19/20 under both) all agree.
**Four flips:**
1. KP13 moderate CG tuples (work counter; ours (3,45),(2,13),(3,43),(2,13),(3,32),(2,13) vs C5's vector
   (3,32),…,(3,33),…).
2. KP13 strong CG tuples (ours (3,35),…,(3,35),…,(3,36),… vs (3,32),…,(3,33),…,(3,32),…, which equals C5).
3. KP13 moderate, region c only: Unsafe's mean ΔE is above Resolve's with our vector (−0.00231 vs −0.00265) and
   below it with C5's (−0.00293). This is a 6e-4 effect on means, and C5 states no conclusion about it.
4. The number of searcher plans added by pricing (KP13 ε 0.3: 14 vs 16; C5's loop also added 16).

None of these touches a stated conclusion: every flip is a work counter or a sub-1e-3 comparison that C5 does not
state.

## 5. Scope, limitations, next step

* Out of scope here: F62–F64, F80 (Leduc); F65–F67 (abstract `c5_audit2` fixtures and Leduc); F69 (S9b); F74–F77
  (S9c, iterative solvers and the incremental loop).
* The LP double oracle (F78, F79) is the exact-oracle analogue of c5_proc D/E; the CFR-driven loop is S9c.
* Python timings are not performance evidence; the augmented-game work counters (histories, information sets,
  continuation evaluations and visits) are in `fixtures.json` (`procA/*/witnesses/*`).
* Next: S9b uses `augmented_lp` as its oracle (V_R*), `deploy` / `exact_E` for reconstructed E, and
  `s9_blueprints.profile(sf, eps, seed, eq='c5', name=...)` (or `c5_equilibrium_profile(name, sf)`) wherever a C5
  target with ε < 1 on KP13 is compared.
