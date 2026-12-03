<!-- SPDX-License-Identifier: BSL-1.0 -->
# S7 follow-up diagnostics: report

Copied from the section of the same name in `docs/native-search.md` (authoritative). Data: `f1/f1.json`, `f2/f2.json`, `f3/f3.json`.


These diagnostics are on branch `claude/native-search-s7-followup`, created from the frozen S7 head (78c19ed).
- Code: `training/s7_followup.py`. Tests: `training/test_s7_followup.py`.
- Results: `results/native-search/s7-followup/{f1,f2,f3}/*.json`.
- PDCFR+ (α 2.3, β 0, γ 5, alternating) is unchanged and τ = 1e-2. Every gap and exploitability is exact (native best responses, `Local.check`).

**Scope under CPU constraints.** The machine was shared with other jobs, so these diagnostics ran without any new search run and without any network training. Each computation took at most a few minutes, single-threaded, under `nice -n 19`. F1 is a static analysis of the archived S7e deployments, F2 uses a small fixed subset of held-out contexts, and F3 uses S7b's 40-context memorization fixture. What was deferred, and its cost, is listed at the end. F4 (documentation reconciliation) is commit 80abb2e; its corrections are listed in that commit message.

### F1. The 7.86-milli LD6 d2 compat-4 deployment (`f1/f1.json`)

**Inputs.**
- The archived deployed complete-strategy averages after 32 outer rounds: `s7/s7c/profiles/ld6-*-0-*.npz`, seed-0 networks.
- S6 cold from `s6/s6b/profiles`; cold is network-independent.

**Measures.**
- **Exact performance-difference split.** NashConv = 2 × exploitability, split into prefix public states and boundary continuations per seat. The parts sum to NashConv; this is checked and tested.
- **Per boundary state:**
  - the exact conditional saddle gap of the deployed continuation average at the deployed prefix ranges;
  - the exploitability after substituting a tight re-solve (fresh nested PDCFR+, ≤ 2,048 iterations, gap ≤ 1e-7) at those ranges.
- **Cross-substitution** of continuation rows between runs.

**LD6 d2, seed 0** (milli; the NashConv parts sum to 2 × exploitability). At d2 the seat-0 prefix gain lies entirely at the root, and the seat-1 prefix gain lies at its first decision after the opening bids 3, 4, 5 (public states 73, 85, 91: the parents of boundary states 74, 86, 92):

| Deployment | Exploitability | Prefix, seat 0 | Prefix, seat 1 | All continuations | Deployed obs-2 conditional gap | All continuations re-solved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold (S6) | 4.743 | 7.07 | 1.64 | 0.78 | 0.0117 | 4.594 |
| original, check | 4.535 | 7.17 | 1.57 | 0.34 | 0.0117 | 4.372 |
| original, policy init | 4.506 | 7.17 | 1.55 | 0.29 | 0.0098 | 4.364 |
| original, compat k = 4 | 4.985 | 6.85 | 2.83 | 0.28 | 0.0103 | 4.915 |
| original, compat k = 16 (69 exhausted) | 18.249 | 34.08 | 1.63 | 0.79 | **0.151** | **2.211** |
| mixed, check | 4.774 | 7.14 | 1.61 | 0.79 | 0.0117 | 4.427 |
| mixed, policy init | 4.814 | 7.24 | 1.58 | 0.80 | 0.0110 | 4.453 |
| **mixed, compat k = 4** | **7.857** | **9.13** | **5.88** | 0.71 | 0.0111 | **7.251** |
| mixed, compat k = 16 | 4.826 | 7.70 | 0.57 | 1.38 | 0.0078 | 4.389 |
| weighted, values (S7c; 4 exhausted) | 8.998 | 5.81 | **9.50** | 2.69 | 0.0733 | 8.514 |
| search, values (S7c; 57 exhausted) | 2.244 | 2.36 | 1.36 | 0.77 | 0.0131 | 1.804 |

**Seat-1 prefix gain by public state** (milli; cold → mixed compat-4): obs 85: 0.68 → 2.46; obs 73: 0.57 → 1.85; obs 91: 0.39 → 1.57.

**Cross-substitution** (milli):

| Prefix | Continuations | Exploitability |
| --- | --- | ---: |
| mixed compat-4 | any other run's (excluding original compat-16) | 7.31–7.69 |
| any other run's (excluding original compat-16) | mixed compat-4 | 4.98–5.53 |

**Fade weights of the complete-strategy average after 32 rounds.** Rounds 1–8 carry 0.03% of the weight, rounds 1–16 carry 1.7%, and rounds 25–32 carry 81.7%.

**Spread across the archived runs.**
- **LD6 d2.** The 27 archived deployments (S6b, S7c and S7e; seed 0, plus S7c original seed 42) span 2.24–18.25 milli, median 4.8. Every evaluation in them is either accepted at τ or counted as exhausted.
- **LD6 d4.** The 25 deployments span only 4.68–5.38. Mixed compat-4 at d4 deploys 4.70. The d4 anatomy (split and gaps, without re-solves) is in `f1.json`.

**Mechanism (located; its trajectory-level cause is unresolved).**
- **The excess is in the outer prefix average, not in the deployed continuations.**
  - Re-solving every continuation exactly at the deployed ranges removes only 0.61 of the 3.11 milli excess over cold.
  - Any other run's continuations under the compat-4 prefix still deploy 7.3–7.7. The compat-4 continuations under other prefixes deploy 5.0–5.5.
  - Seat 1's prefix gain triples, from 1.6 to 5.9 milli, at its responses to opening bids 3/4/5. Seat 0's root gain rises from 7.1 to 9.1.
- **Ruled out:**
  - **Exhausted budgets.** The compat-4 run has 0 exhausted evaluations.
  - **Residual gaps of the deployed continuations.** At obs 2 the deployed conditional gap is 0.0111, against 0.0117 for cold, and the continuations hold 0.71 of 15.7 milli of NashConv.
  - **Early, heavily warm-started solves.** Rounds 1–16 carry 1.7% of the average's weight, and swapping all continuations does not remove the excess.
  - **Deployment-vs-search mismatch in the continuations.** The hand-off control, an exact re-solve at the deployed ranges, gives 7.25.
  - **Which continuation was deployed.** It is the fade-weighted average of the network candidate (when accepted: 96 of 320 evaluations) and the corrective solve averages. By the cross-substitution, it does not matter.
- **A different failure mode from the original-network k = 16 outlier.** That run's excess (18.2 milli) is in the continuations: 69 exhausted solves and a deployed obs-2 gap of 0.15, and re-solving them gives 2.2 milli.
- **The weighted values-mode outlier (9.0 milli) shares the compat-4 signature.** It too has seat-1 prefix gains (9.5 milli) at the same states.
- **Interpretation.** τ bounds each local conditional gap at 1e-2, which exceeds the whole deployed exploitability (≈ 5e-3). Every accepted continuation is one of many ε-equilibria with different typed values, and those values drive the outer PDCFR+ iterate. After only 32 rounds the prefix average is sensitive to which ones were selected. At d2 the spread across exact-τ runs is 2.2–9.0 milli without exhaustion effects. The compat-4 run's trajectory also differs visibly: 8 unreached (zero joint mass) evaluations, against 3–4 in every other archived d2 run.
- **Unresolved.** Which updates' boundary values moved seat 1's prefix average cannot be recovered from the archived artefacts, which store no per-state or per-round log. It needs a traced re-run, which is deferred.
- **No seed-42 replication was run** (deferred, below). The seed-0 caveat of S7e therefore stands.

### F2. Teacher-propagated vs network-propagated beliefs (`f2/f2.json`)

**Setup.**
- Held-out S7a contexts: reached, not coinciding with train, rng 17.
- **Selection.**
  - LD6: 16 at obs 2 (d2) and obs 4 (d4), plus 16 elsewhere per cut.
  - Leduc: 16 per cut.
- Seed-0 networks.
- **Candidate.** The network's policy head is read at every public state of the subtree. The ranges fed to it below the boundary are propagated from the context's ranges either (a) by the exact target continuation (teacher, as in the S7b training rows) or (b) by the network's own policy, as deployed.
  - With (b), the candidate equals `FrozenNetwork.reconstruct` bitwise (tested).
- **Range drift.** The total variation between the normalized ranges of (a) and (b), averaged over the public states below the boundary.
- **Value error.** The per-type mean absolute error, on types with mass, of the candidate's exact on-policy and best-response values against the target's.

| Network, contexts | n | Range drift | Gap q50, teacher / network | Gap mean | Accepted at τ | On-policy value error | BR value error | Share where the teacher's gap is lower |
| --- | ---: | ---: | --- | --- | --- | --- | --- | ---: |
| Leduc original | 64 | 0.116 | 0.180 / 0.181 | 0.585 / 0.705 | 0.141 / 0.141 | 0.514 / 0.543 | 0.485 / 0.527 | 0.42 |
| Leduc mixed | 64 | 0.090 | 0.254 / 0.212 | 0.423 / 0.354 | 0.000 / 0.000 | 0.381 / 0.385 | 0.352 / 0.329 | 0.30 |
| LD6 original, obs 2 | 16 | 0.289 | 0.393 / 0.394 | 0.391 / 0.391 | 0 / 0 | 0.139 / 0.139 | 0.230 / 0.230 | 0.69 |
| LD6 original, obs 4 | 16 | 0.380 | 0.188 / 0.181 | 0.190 / 0.187 | 0 / 0 | 0.019 / 0.008 | 0.049 / 0.035 | 0.44 |
| LD6 original, other states | 32 | 0.106 | 3.1e-6 / 3.1e-6 | 1.3e-4 / 1.3e-4 | 1 / 1 | 0.0000 / 0.0000 | 0.0001 / 0.0001 | 0.44 |
| LD6 mixed, obs 2 | 16 | 0.213 | 0.0876 / 0.0874 | 0.108 / 0.109 | 0 / 0 | 0.075 / 0.075 | 0.063 / 0.063 | 0.50 |
| LD6 mixed, obs 4 | 16 | 0.244 | 0.077 / 0.072 | 0.058 / 0.056 | 0 / 0 | 0.145 / 0.146 | 0.122 / 0.121 | 0.19 |
| LD6 mixed, other states | 32 | 0.082 | 0.0112 / 0.0113 | 0.0171 / 0.0176 | 0.469 / 0.469 | 0.031 / 0.031 | 0.013 / 0.013 | 0.50 |

**F2 findings.**
- **Belief drift is real but not the cause of the errors.**
  - The network's own propagation moves the ranges below the boundary by a mean TV of 0.08–0.38, largest at LD6 obs 2 and obs 4.
  - Feeding the teacher's ranges instead leaves acceptance identical in every group, and median gaps within 0.007 on LD6.
  - At LD6 obs 2 the two candidates are indistinguishable (mixed 0.0876 / 0.0874; original 0.393 / 0.394).
  - Teacher propagation is better in only 19–69% of contexts, and in Leduc mixed it is worse at the median (0.254 against 0.212).
- **The S7 candidate failures are policy-head error, not self-induced belief drift.** They hold given the right beliefs.
- **Value errors match as well:** within 0.001, except LD6 original obs 4 (on-policy 0.019 teacher against 0.008 network).
- **Caveat.** 16–64 contexts per group, seed 0 only (about 1 minute per 64 contexts).

### F3. Is the saddle gap a representation problem? (`f3/f3.json`)

**Fixture.** S7b's memorization set: the first 40 train contexts of Leduc d2. One free logit vector is used per (context, information-set row) of the continuation: no parameter sharing, 1,260 rows in total.

**The exact objective, `ContinuationGame`.** A torch evaluation of each context's continuation game at its ranges, with typed best responses by backward induction.
- It equals `Local.check` to 8.9e-16 on the targets and on random policies.
- `test_s7_followup` checks it against brute force over pure strategies on Kuhn d1 and against `Local.check` on Leduc, with a finite-difference check of its gradient.

**Arms** (Adam):
- **imitation:** S7b's policy loss, the mean KL(target ‖ π) over rows; lr 0.05, from uniform logits.
- **direct:** the exact conditional saddle gap, minimized by its subgradient; lr 0.1, 300 steps, from uniform and from the imitation point.

**Targets themselves.** Gap q50 2.8e-6, max 1.7e-5, 100% accepted.

**Target consistency for a shared representation.** No row of one context has the same network input as a row of another context (same public state, identical normalized ranges of both seats; 0 shared inputs).

| Free logits, 40 contexts | Steps | Mean KL to target | Gap q50 | Gap q90 | Gap max | Accepted at τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| imitation | 100 | 0.0136 | 0.068 | 0.096 | 0.103 | 0.000 |
| imitation | 150 | 0.0080 | 0.040 | 0.058 | 0.062 | 0.000 |
| imitation (S7b memorization level) | 200 | 0.0054 | 0.026 | 0.039 | 0.042 | 0.025 |
| imitation | +10 | 0.0021 | 0.011 | 0.015 | 0.022 | 0.450 |
| imitation | +30 | 0.00054 | 0.0028 | 0.0044 | 0.0063 | 1.000 |
| imitation | +100 | 0.00012 | 0.00071 | 0.0010 | 0.0013 | 1.000 |
| direct, from uniform | 100 | 0.344 | 0.019 | 0.042 | 0.079 | 0.125 |
| direct, from uniform | 300 | 0.326 | 0.0046 | 0.017 | 0.072 | 0.650 |
| direct, from imitation (KL 0.0054) | 10 | 0.013 | 0.0070 | 0.043 | 0.087 | 0.625 |
| direct, from imitation | 100 | 0.070 | 0.00036 | 0.0084 | 0.019 | 0.925 |
| direct, from imitation | 300 | 0.089 | 0.000093 | 0.0087 | 0.025 | 0.925 |
| S7b shared NNUE, memorized (archived) | 3,000 | 0.0071 | 0.196 | – | – | 0.075 |

**F3 findings.**
- **Representation (parameter sharing).**
  - At the memorization KL (≈ 0.005–0.008), free logits have median gaps of 0.026–0.040, against 0.196 for the shared network at KL 0.007.
  - At equal average imitation loss, the shared network places its error where the gap is 5–7× larger.
- **Objective (imitation vs saddle gap).** Even without sharing, KL 0.007 is not accurate enough for τ: 0–2.5% are accepted. On this fixture the gap is roughly 5 × KL. Acceptance needs KL ≲ 0.002 (45%), and KL ≈ 5e-4 for all 40.
- **Optimizing the gap directly reaches acceptance far from the targets.**
  - From uniform: 65% accepted at KL 0.33 in 300 steps.
  - From the imitation point: 92.5% accepted after 100 steps, with KL rising to 0.07.
  - Many acceptable continuations lie far from the selected ε-equilibrium. Imitating one selection is a strictly harder goal than being acceptable.
  - The subgradient path is not monotone (82.5–92.5% between steps 100 and 300), and it did not converge in this budget.
- **The targets are not inconsistent.** Each passes at ≤ 1.7e-5, and no two contexts collide on a network input.
- **Answer.** The S7b failure is a representation and objective problem.
  - The imitation loss is about 10× too coarse a proxy for the τ-acceptance region.
  - Parameter sharing worsens the gap at a given loss by another 5–7×.
  - A gap-aware (best-response) objective reaches acceptance with free parameters.
  - Whether a shared NNUE trained on such an objective would also do so is untested: that would need training.

### Deferred (CPU constraint) and estimated cost

- **F1 seed-42 replication of the S7e in-search runs.**
  - Scope: LD6 d2 and d4, mixed seed-42 network (`s7b/ld6-42-mixed.pt.gz` exists), modes cold, check, policy init, compat-4 and compat-16, 32 rounds, same τ and rules.
  - Cost: the archived runs take 7–12 s each, so 10 runs plus the F1 anatomy (re-solves ≈ 20 s per d2 profile) and per-round exploitability traces (32 × 0.025 s) come to about 5 CPU-minutes single-threaded.
  - Needs a driver that writes outside the archived `s7/s7c/`; `s7_repeat.py` writes there.
- **F1 traced re-run of seed-0 d2.** Compat-4 against init and compat-16, with per-round deployed exploitability and the per-state evaluation log, to find which updates moved seat 1's prefix average. About 1 CPU-minute.
- **F3 at scale.**
  - A converged direct optimization: about 0.6 s per step for 40 contexts.
  - A smoothed-BR or LP variant.
  - Training a shared NNUE on a gap-aware objective. This is training, so it is excluded here: hours.
- **F2 on seed 42 and on more contexts.** About 1 minute per 64 contexts.

## Reproduce

```bash
cd cpp && cmake --preset gcc-release && cmake --build --preset gcc-release -j3 && ctest --preset gcc-release && cd ..
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
(cd training && python -m unittest test_native_search test_cpp_backend test_recursive_depth)
out=results/native-search                  # or an empty directory; runs are skipped if their trace exists
bash training/run_native_search.sh "$out" all   # stage B, stage C matrix, deepening, stage D, timing, zero range (~30 min)
python training/report_native_search.py "$out"   # report.md, summary.json, leduc-convergence.png
bash training/run_native_search.sh "$out" s2      # S2: runs, storage.json, decomposition.json under $out/s2s3 (~15 min)
python training/report_native_search_s2.py "$out/s2s3"
bash training/run_native_search.sh "$out" s3      # S3a arms, S3c (B) transfers, interaction.json (~45 min)
bash training/run_native_search.sh "$out" s3c     # S3c (A) provisional evaluation before commit (~4 min)
python training/report_selective_search.py "$out/s2s3"   # s3-report.md
(cd training && python -m unittest test_selective_search)
bash training/run_native_search.sh "$out" s4      # S4: adaptive budgets, LD6 d4, typed-error audit (~30 min)
python training/report_native_search_s4.py "$out/s4"
(cd training && python -m unittest test_adaptive_budget)
bash training/run_native_search.sh "$out" s5-0    # S5-0 instrumentation re-run of the S4 reference rows
bash training/run_native_search.sh "$out" s5a     # S5a replay parity, storage and time scaling (~2 min)
bash training/run_native_search.sh "$out" s5b     # S5b compact commitments, LP witnesses, deterrence controls (~5 min)
bash training/run_native_search.sh "$out" s5c     # S5c memory accounting, always-solve + commitment option (~2 min)
python training/report_native_search_s5.py "$out"        # s5/report.md
(cd training && python -m unittest test_s5)
python training/neural_parity.py --output "$out/s6/s6a/parity.json"   # S6a frozen-network parity (~3 min)
python training/neural_reconstruction.py --output "$out/s6/s6b"   # S6b modes x configurations (~15 min)
python training/neural_deployment.py --input "$out/s6/s6b" --output "$out/s6/s6c/deployment.json"   # S6c (~5 min)
python training/neural_scaling.py --input "$out/s6/s6b" --output "$out/s6/s6d/scaling.json"   # S6d (~3 min)
python training/report_native_search_s6.py "$out"        # s6/report.md
(cd training && python -m unittest test_s6)
for c in round d2 d4 d5; do python training/search_contexts.py --game leduc --cut $c --output "$out/s7/s7a/leduc-$c.npz"; done   # S7a (~4 min)
for c in d2 d4; do python training/search_contexts.py --game ld6 --cut $c --output "$out/s7/s7a/ld6-$c.npz"; done     # S7a LD6 (~3 h)
for s in 0 42; do for a in eq search mixed weighted mixed-br; do python training/search_training.py --game leduc --seed $s --arm $a --output "$out/s7/s7b/leduc-$s-$a.pt.gz"; done; done   # S7b (LD6 likewise)
for s in 0 42; do for a in original eq search mixed weighted mixed-br; do python training/search_evaluation.py --game leduc --seed $s --arm $a; done; done
python training/selection_diagnostic.py; python training/selection_diagnostic.py --memorize
for a in original eq mixed weighted mixed-br; do python training/s7_repeat.py --game leduc --seed 0 --arm $a --deploy; done   # S7c (LD6 likewise)
for g in leduc ld6; do for a in original mixed; do python training/window_correction.py --game $g --arm $a --per-case 24; done; done   # S7d
for g in leduc ld6; do python training/warm_starts.py --game $g --arm original; done; python training/warm_starts.py --game leduc --arm mixed   # S7e offline (LD6 ~15 min)
for g in leduc ld6; do for a in original mixed; do python training/s7_repeat.py --game $g --seed 0 --arm $a --modes init,compat4,compat16 --suffix=-warm; done; done   # S7e in search
python training/report_native_search_s7.py "$out"        # s7/report.md
python training/s7_followup.py f1   # S7 follow-up F1: static anatomy of the archived LD6 deployments (minutes)
python training/s7_followup.py f2   # F2: teacher- vs network-propagated beliefs (about 1 minute)
python training/s7_followup.py f3   # F3: free-logit imitation vs direct exact-gap optimization (about 7 minutes)
(cd training && python -m unittest test_s7_followup)
(cd training && python -m unittest test_s7)
```

**Single runs.** For example: `python training/run_native_search.py --game leduc --horizon d4 --boundary nested --nested-iterations 256 --rounds 1024 --output /tmp/x.jsonl`. Deepening ladders use `--horizon d2,d4,full --reuse compatible --rounds 128`.

**References.** The reference policies, `results/native-search/reference/*.npz`, are regenerated automatically when missing.

[Results](../results/native-search/) · [Report tables](../results/native-search/report.md)
