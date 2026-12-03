<!-- SPDX-License-Identifier: BSL-1.0 -->
# S9a: independent exact reproduction of the C5 fixtures (RPS*, KP3, KP13)

Contract: `docs/c5-procedural-frontier.md` §8 (S9a) at `c9ae489`; fixtures F52–F67
(`docs/c5-safe-blueprint-improvement.md` §7) and F68–F80 (`c5-procedural-frontier.md` §10).

**Reproduce.** From `training/`:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python s9a_reproduce.py   # ~25 s
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python -m pytest -q test_s9_reference.py

Outputs: `results/s9/s9a/fixtures.json` (every number and the fixture table) and `results/s9/s9a/strategies.npz`
(blueprints, candidates and deployed strategies as behaviour arrays or realizations).

## 1. Independence and conventions

* **No C5 code** is imported, loaded or copied. `c5_proc.py` / `c5_safe.py` were read for definitions only
  (blueprint recipe, seeds, frontier keys and types, instance list, the AB game, the mixture counterexample).
  The C5 `*_out.txt` numbers are comparison targets.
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

Status counts: **reproduced 242, finding 31, out of scope 12** (every row in `fixtures.json`). All 31 findings
are explained by two causes (§4): 29 by F-eq and 2 by F57.

| ID | Fixture | Target (C5) | Ours | Tol | Status |
|---|---|---|---|---|---|
| F52 | RPS* / RPS+ equilibria (1/7, 3/7, 3/7), (0.4, 0.4, 0.2) | exact | max error 5.6e-17 | 1e-9 | reproduced |
| F52 | single-valued leaves constant (spread) | 0 | 5.6e-17 / 2.2e-16 | 1e-12 | reproduced |
| F52 | pure-R vertex exploitability RPS* / RPS+ | 0.5 / 1.0 | 0.5 / 1.0 | 1e-12 | reproduced |
| F53 | multi-valued recovers equilibria (exploitability) | 0 | 0 / 1.1e-16 | 1e-9 | reproduced |
| F53 | CG: 2 additions; RPS* 0.167 → 0.179 → 0; RPS+ 1 → 0.8 → 0 | as stated | 1/6, 5/28, 0; 1, 0.8, 0 | 1e-9 | reproduced |
| F54 | Resolve / Maxmargin / best / joint ΔE ≤ 0, every instance (KP3, KP13, all qualities, 1 and 2 regions) | all | 164/164 | 1e-9 | reproduced |
| F54–57 | part 2 mean/worst ΔE, both regions (40 numbers) | c5_safe_out | 36 equal | 5e-5 | 4 findings (F-eq: KP13 Unsafe) |
| F55 | Unsafe worsens strong KP3, worst | +0.1572 | +0.157175 | 5e-5 | reproduced |
| F56 | Maxmargin t* = 0 | 164/164 | 164/164 | 1e-9 | reproduced |
| F57 | joint ≤ best inside Resolve ≤ Resolve, every instance | all | per-region best (C5's composition) holds on 151/164; fails on KP13 moderate 12/20, strong 1/20 | 1e-9 | **finding F57** |
| F57 | same with the regions coordinated (ours) | — | 164/164 | 1e-9 | reproduced |
| F58 | gift splitting violations split / unsplit / joint; mean ΔE | 0/2/0; −0.0481, −0.0509, −0.0612 | 0/2/0; −0.048124, −0.050936, −0.061212 | 5e-5 | reproduced |
| F59 | single-valued worse than blueprint, KP3 1/5/6, KP13 0/3/6 of 6 | as stated | same; and the **best** point of the single-valued optimal face is worse in the same counts | exact | reproduced |
| F59–61 | part 4 NC_bp and mean ΔNC (8 methods × 6 game-qualities) | c5_safe_out | KP3: 27/27 equal; KP13 weak: 9/9 except single_eq | 5e-5 | 19 findings (F-eq) |
| F60 | exact / CG / own portfolio never worse | 18/18 per row | 18/18 per row | 1e-9 | reproduced |
| F60 | CG = exact | 0 | ≤ 2.2e-16 | 1e-9 | reproduced |
| F60 | CG (rounds, witnesses added), erratum counts | KP3 e.g. strong (2,6),(2,3)…; KP13 weak (3,44),(2,13),(3,43),… | identical for KP3 and KP13 weak | exact | 2 findings (F-eq: KP13 ε < 1) |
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

### c5_safe part 2, both regions (mean/worst ΔE; Maxmargin t* = 0 in 20/20 everywhere)

| Row | Unsafe | Resolve | Maxmargin | best in Resolve (per region) | best in Resolve (coordinated, ours) | joint |
|---|---|---|---|---|---|---|
| KP3 moderate | −0.0334/+0.0718 | −0.0307/+0.0000 | −0.0881/−0.0316 | −0.1079/−0.0185 | −0.1523/−0.0458 | −0.1556/−0.0458 |
| KP3 strong | +0.1085/+0.1572 | −0.0013/+0.0000 | −0.0070/−0.0032 | −0.0110/−0.0028 | −0.0134/−0.0046 | −0.0138/−0.0046 |
| KP13 moderate | −0.0790/−0.0159 [C5 −0.0696/−0.0081] | −0.1134/−0.0646 | −0.0921/−0.0507 | −0.1133/−0.0640 | −0.1421/−0.0921 | −0.1569/−0.0921 |
| KP13 strong | +0.0476/+0.0744 [C5 +0.0566/+0.1155] | −0.0070/−0.0038 | −0.0060/−0.0037 | −0.0097/−0.0068 | −0.0106/−0.0074 | −0.0120/−0.0080 |

### c5_proc C/D (LP side, KP13 s=0)

| ε | E_bp | fixed-continuation optimum | bias-portfolio LP | E* | LP double oracle: none / none+bias / pricing |
|---|---|---|---|---|---|
| 0.3 | 0.130146 [0.1302] | 0.086275 | 0.064871 [0.0649] (99%) | 0.064103 | 66% / 99% / **100%** (14 plans, 43 witnesses, 3 rounds) |
| 0.03 | 0.071081 [0.0711] | 0.066963 [0.0679] | 0.064213 [0.0642] (98%) | 0.064103 | 59% / 98% / **100%** (17 plans, 37 witnesses, 5 rounds) |

The CFR-based C/D rows (budgets, schedules, warm starts) are S9b/S9c.

## 4. Findings (disagreements with the Python reference)

**F-eq: the KP13 blueprints with ε < 1 are not uniquely defined.** *Instance:* KP13, ε = 0.3, seeds 100–102:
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

**F57: "joint ≤ best inside Resolve ≤ Resolve on every instance" fails for C5's per-region composition.**
*Instance:* KP13 moderate, both regions, seed 0: Resolve ΔE −0.126801, per-region best inside Resolve −0.122680,
joint −0.161159. Our method values equal C5's per instance (Resolve, best and joint do not involve player 0's
blueprint), and C5's own printed means show it (best −0.1133 > Resolve −0.1134 on KP13 moderate). Counts: KP13
moderate 12/20, strong 1/20 (KP3 none). *Diagnosis:* each region's "best point" minimizes the full BR with the
**other region at the blueprint**; the composition of two independently best points is not the best point of the
product Resolve set, and can lie above an arbitrary feasible combination. With the regions optimized jointly inside
the product of their Resolve sets (`resolve_regions(..., 'best_joint')`), joint ≤ best ≤ min(Resolve, per-region
best) holds on all 164 instances. The ordering claim of F57 holds for the coordinated definition only.

**Not a disagreement, but a limit of the Kuhn substitute for F71:** Kuhn continuations have one own decision level
below the frontier, so naive per-infoset averaging coincides with realization weighting there (error 1e-16). The
discriminating cases are the two-level counterexamples (0.75 vs 0.50, 0.70 vs 0.50), reproduced exactly; the
Leduc row is out of scope.

**Selection dependence (control, ours).** Several C5 rows are LP-vertex selections (single-valued, Resolve,
Maxmargin, Unsafe, bias). Our vertices coincide with C5's on every row checked; to make the F59 conclusion
selection-independent we also computed the **best** point of the single-valued optimal face: it is worse than the
blueprint in exactly the same counts (KP3 1/5/6, KP13 0/3/6 of 6), and for F70 the missing gap is > 0.1 on the
whole optimal face.

## 5. Scope, limitations, next step

* Out of scope here: F62–F64, F80 (Leduc); F65–F67 (abstract `c5_audit2` fixtures and Leduc); F69 (S9b); F74–F77
  (S9c, iterative solvers and the incremental loop).
* The LP double oracle (F78, F79) is the exact-oracle analogue of c5_proc D/E; the CFR-driven loop is S9c.
* Python timings are not performance evidence; the augmented-game work counters (histories, information sets,
  continuation evaluations and visits) are in `fixtures.json` (`procA/*/witnesses/*`).
* Next: S9b uses `augmented_lp` as its oracle (V_R*), and `deploy` / `exact_E` for reconstructed E.
