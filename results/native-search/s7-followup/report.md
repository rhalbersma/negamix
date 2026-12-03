<!-- SPDX-License-Identifier: BSL-1.0 -->
# S7 follow-up diagnostics: report

Copied from the section of the same name in `docs/native-search.md` (authoritative). Data: `f1/f1.json`, `f1/trace-ld6-d2-0-mixed.json`, `f1/seed42.json`, `f2/f2.json`, `f3/f3.json`, `f3/f3b.json`, `f3/f3c.json`, `f3/f3d.json`.


These diagnostics are on branch `claude/native-search-s7-followup`, created from the frozen S7 head (78c19ed).
- Code: `training/s7_followup.py`. Tests: `training/test_s7_followup.py`.
- Results: `results/native-search/s7-followup/{f1,f2,f3}/*.json`.
- PDCFR+ (α 2.3, β 0, γ 5, alternating) is unchanged and τ = 1e-2. Every gap and exploitability is exact (native best responses, `Local.check`).

**Scope under CPU constraints.** The machine was shared with other jobs, so these diagnostics ran without any new search run and without any network training. Each computation took at most a few minutes, single-threaded, under `nice -n 19`. F1 is a static analysis of the archived S7e deployments, F2 uses a small fixed subset of held-out contexts, and F3 uses S7b's 40-context memorization fixture. What was deferred, and its cost, is listed at the end. F4 (documentation reconciliation) is commit 80abb2e; its corrections are listed in that commit message. In the continuation of PR #106, F1b re-ran the seed-0 LD6 d2 searches (about 1 CPU-minute, load < 1); still no training.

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
- **Which rounds.** The archived artefacts store no per-round log. The traced re-run below (F1b) answers the question, and it revises the attribution: the seat-1 gains are caused by seat 0's root average.
- **Seed 42** is replicated in F1c below.

### F1b. Traced re-run of the seed-0 LD6 d2 runs (`f1/trace-ld6-d2-0-mixed.json`)

**Setup.**
- The S7e/S6b configurations (mixed seed-0 network; modes compat-4, policy init, compat-16 and check) are stepped one outer round at a time (`s7_followup.py f1trace`).
- Logged per round:
  - the prefix current policy and average numerator (`Search.state()`);
  - the new evaluation-log entries per boundary state;
  - the evaluations of the round's last seat update;
  - the deployed exploitability.
- Run with load average < 1; about 1 CPU-minute.

**Reproduction.** All four deployments equal the archived S7c/S7e profiles **bitwise** (max |Δ| = 0). Compat-4 deploys 7.8566 milli.

**Exact round attribution.**
- **Telescoping identity.** The prefix average numerator obeys A_t = f_t A_{t−1} + c_t, with f_t = ((t − 1)/t)^5. Hence A_T = Σ_t (Π_{s>t} f_s) c_t, with residual 8.9e-16 (tested).
- **Gain split by round.** The deployed prefix row is A_T / Σ_a A_T, linear in the contributions. So each seat's prefix gain own(I) (max_a Q^BR − σ̄ · Q^BR) splits exactly over rounds, and the parts sum to the F1 region split (tested).

**Result 1: seat 1's gains have no culprit round.** At public states 73/85/91, weight-normalized, compat-4's seat-1 deviation is about 3.6× init's in every round from round 1 (compat-4 5.5–8.0 milli per unit weight; init 1.4–2.2; compat-16 0.5–0.9). Seat 1's own iterates there are nearly identical across runs: at obs 73 in round 25, (0.368, 0.632) against (0.371, 0.629). Its responses are equally good or bad in every round. What differs is the final best-response value Q^BR it is measured against, which is set by seat 0's policy.

**Result 2: seat 0's root average carries the excess** (exact prefix-row swaps between deployments, milli):

| Into compat-4 (7.857), from | Seat-0 root rows | Seat-1 rows at 73/85/91 |
| --- | ---: | ---: |
| policy init (4.814) | **5.586** | 7.336 |
| check (4.774) | **5.609** | 7.289 |
| compat-16 (4.826) | **5.103** | 7.754 |

The reverse swaps agree. Compat-4's root rows inside init give 7.073, inside check 7.013, and inside compat-16 7.586. Compat-4's seat-1 rows inside the others give only 4.93–5.34.

**Result 3: which rounds built that root average.** Compat-4's weighted root contributions of a window of rounds were replaced by init's (exact, renormalized; milli):

| Rounds swapped | None | 1–8 | 9–16 | 17–24 | 25–32 | 17–32 | 1–32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exploitability | 7.857 | 7.857 | 7.943 | 7.459 | **5.897** | 5.500 | 5.586 |

- **Same pattern with the other controls:** with check, the 25–32 swap gives 5.922; with compat-16, 5.246.
- **Single-round swaps of rounds 25–28** each remove 0.30–0.37 milli.
- **Size of the difference.** The root iterates of compat-4 and init differ by a mean TV per type of:
  - ≤ 0.03 in rounds 1–11;
  - 0.04–0.12 in rounds 12–19, the divergence;
  - 0.003–0.019 in rounds 20–32.

  The final root averages differ by TV 0.011 (die 1) and 0.028 (die 2), and by ≤ 0.003 for the other dice: the low-die bluff mix of the opening bid.

**Mechanism.**
- **The excess is built in the late rounds, not the early warm-started ones.** Compat-4's boundary values, each within τ, send seat 0's opening-bid iterate on a different path from round 12. The late iterates (rounds 25–32, 82% of the average's weight) keep a small offset in the low-die bluff mix, about 1–2% TV. That offset alone moves the deployment from 5.9 to 7.86 milli, by making seat 1's otherwise ordinary responses at 73/85/91 exploitable against it.
- **Co-occurrence, not proven cause.** The divergence starts at the rounds where only compat-4 has extra unreached (zero joint mass) obs-2 evaluations: rounds 11, 12, 18 and 19, against 15–16 (init, check) and 14–15 (compat-16). Obs 50 is also unreached at rounds 15–16 under compat-4.
- **Sensitivity of the outer average.** Roughly 1 milli of deployed exploitability per 1% TV of the late opening-bid mix: at 32 rounds, different τ-accepted ε-equilibria can move the deployment by this much without any exhausted solve.

### F1c. Seed-42 replication of the S7e in-search runs (`f1/seed42.json`)

**Setup.** `s7_followup.py f1seed42` reruns the S7e configurations with the mixed seed-42 network (`s7b/ld6-42-mixed.pt.gz`):
- LD6 d2 and d4, 32 rounds, τ = 1e-2, the same fixed rule and budgets;
- modes cold, check, policy init, compat-4 and compat-16;
- each run stepped one round at a time with the F1/F1b instrumentation;
- run with load average < 1.5.

Cold is network-independent and equals the archived S6 cold profile bitwise at both cuts. Work is total history visits ÷ cold.

| Cut, mode | Seed 0: work ÷ cold, deployed milli (S7e) | Seed 42: work ÷ cold | Seed 42: deployed milli | Seed 42: exhausted (max residual) | Seed 42: prefix gain seat 0 / seat 1 | Seed 42: all continuations re-solved |
| --- | --- | ---: | ---: | --- | --- | ---: |
| d2 cold | 1, 4.74 | 1 | 4.743 | 0 | 7.07 / 1.64 | 4.594 |
| d2 check | 0.94, 4.77 | 1.028 | 5.104 | 0 | 7.06 / 1.62 | 4.693 |
| d2 policy init | 0.71, 4.81 | 1.011 | 5.199 | 15 (0.016) | 7.34 / 1.61 | 4.816 |
| d2 compat-4 | **0.59**, **7.86** | **0.609** | 5.599 | 0 | 6.99 / 2.88 | 5.210 |
| d2 compat-16 | 0.64, 4.83 | 0.995 | **9.882** | 30 (0.025) | 6.76 / **9.31** | 8.441 |
| d4 cold | 1, 4.68 | 1 | 4.683 | 0 | 7.78 / 1.37 | – |
| d4 check | 1.03, 4.74 | 1.034 | 4.732 | 0 | 7.86 / 1.38 | – |
| d4 policy init | 1.08, 4.98 | 1.221 | 4.873 | 0 | 7.11 / 2.40 | – |
| d4 compat-4 | 0.78, 4.70 | 0.638 | 4.717 | 0 | 7.80 / 1.40 | – |
| d4 compat-16 | **0.36**, 4.93 | **0.507** | 5.037 | 0 | 8.10 / 1.74 | – |

**Root-average swaps at seed 42** (milli). Compat-k with the seat-0 root rows of policy init or cold; the reverse; and only rounds 25–32 of the root contribution taken from the other run:

| Cut, base | Other | Base with other's root | Other with base's root | Rounds 25–32 swapped |
| --- | --- | ---: | ---: | ---: |
| d2 compat-4 (5.599) | init · cold | 5.067 · 5.082 | 5.739 · 5.265 | 4.707 · 4.721 |
| d2 compat-16 (9.882) | init · cold | **5.182 · 5.206** | **9.961 · 9.485** | **4.569 · 4.620** |
| d4 compat-4 (4.717) | init · cold | 5.140 · 4.680 | 4.449 · 4.720 | 5.143 · 4.679 |
| d4 compat-16 (5.037) | init · cold | 5.319 · 4.858 | 4.590 · 4.862 | 5.322 · 4.858 |

**F1c findings.**
- **The work result replicates with a seed-dependent best k.**
  - At seed 42, compat-4 cuts the corrective work to 0.61× (d2) and 0.64× (d4) of cold.
  - Compat-16 cuts d4 to 0.51×, but at d2 it saves nothing (0.995×) and exhausts 30 solves.
  - Seed 0's best cases were 0.59× (d2 compat-4) and 0.36× (d4 compat-16). The S7e caveat (k must match π's accuracy) holds across seeds; the best k is not stable.
- **The deployment outlier recurs at seed 42, in a different mode.** At seed 0 the outlier was d2 compat-4 (7.86). At seed 42 compat-4 deploys 5.60, and the outlier is d2 compat-16 (9.88 milli).
- **Its mechanism is the same as seed 0's (F1b).**
  - Seat 1's prefix gain rises to 9.31 milli, at its responses after the opening bid.
  - Re-solving every continuation exactly removes only 1.4 milli (8.44).
  - Swapping in policy init's or cold's root rows drops it to 5.18–5.21. Conversely, compat-16's root rows put into the init or cold deployment raise them to 9.96 or 9.49.
  - Swapping only rounds 25–32 of the root contribution gives 4.57–4.62.
  - Unlike seed 0, this run also has 30 exhausted solves (residual ≤ 0.025) and a deployed obs-2 gap of 0.090, but the continuations hold only 3.7 of the 19.8 milli of NashConv.
- **d4 has no outlier at either seed** (4.68–5.04 milli). Root swaps there move the deployment by ≤ 0.5 milli.
- **Conclusion.** At 32 outer rounds, the deployed average is sensitive to the late opening-bid mix of seat 0, which the τ-accepted boundary selections steer. Warm-started (compat) runs produced the two largest d2 deployments at both seeds. That is a recurring risk of the compat-k warm start at d2, with no seed-independent safe k, though not a deterministic consequence of it.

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
- **Shared network against free logits at matched KL** (attained points; separated and qualified in F3c).
  - At the memorization KL (≈ 0.005–0.008), free logits have median gaps of 0.026–0.040, against 0.196 for the shared network at KL 0.007.
  - At this accuracy level, the shared network's training result places its error where the gap is 5–7× larger. F3c shows the sign reverses at a coarser level, so this is not a fixed capacity penalty.
- **Objective (imitation vs saddle gap).** Even without sharing, KL 0.007 is not accurate enough for τ: 0–2.5% are accepted. On this fixture the gap is roughly 5 × KL. Acceptance needs KL ≲ 0.002 (45%), and KL ≈ 5e-4 for all 40.
- **Optimizing the gap directly reaches acceptance far from the targets.**
  - From uniform: 65% accepted at KL 0.33 in 300 steps.
  - From the imitation point: 92.5% accepted after 100 steps, with KL rising to 0.07.
  - Many acceptable continuations lie far from the selected ε-equilibrium. Imitating one selection is a strictly harder goal than being acceptable.
  - The subgradient path is not monotone (82.5–92.5% between steps 100 and 300), and it did not converge in this budget.
- **The targets are not inconsistent.** Each passes at ≤ 1.7e-5, and no two contexts collide on a network input.
- **Answer** (the three sources are separated in F3c).
  - Objective mismatch: at the KL a learner reaches (0.007), the imitation objective does not deliver acceptance, although its optimum would (about 10× more accuracy is needed on the measured path).
  - Shared-network solutions allocate error differently at matched KL. At the memorization level that costs another 5–7×, but it is not a fixed penalty.
  - The free-logit optimization failure is a step-size effect (F3d).
  - A gap-aware (best-response) objective reaches acceptance with free parameters. Whether a shared NNUE trained on it would is untested: that needs training.

### F3b. The free-logit contexts still rejected, classified (`f3/f3b.json`)

**Reproduction.** `s7_followup.py f3b` reproduces F3's imitation and direct paths exactly: KL 0.005421152147928901, then a final median gap of 9.32e-5 with 92.5% accepted. The torch gap and the native check agree to 1.2e-15 on the final iterates.

**Classes and how each is certified.**
- **Objective mismatch.** The optimized quantity differs from the acceptance test. Here the direct objective is the exact conditional saddle gap, equal to the native check to 1.2e-15. The logits are per context, so the mean objective is separable and no context is traded against another. **None** fall in this class.
- **Optimization failure (feasible point certified by exact check).** A point with gap ≤ τ exists within the parameterization.
  - The certificate is constructive: a fresh exact nested PDCFR+ solve at the context's ranges (≤ 8,192 iterations, tolerance 1e-10) is mapped to logits (log policy).
  - The masked softmax reproduces it (tested), and its gap is computed by the native exact check.
- **Certified infeasible.** This requires an exact lower bound on the minimum gap above τ, e.g. an exact convex or LP minimum, or a dual bound. A local optimizer's minimum is not one.
  - The exact lower bound used here is 0: the gap is ≥ 0 for every continuation policy (BR_0 + BR_1 ≥ u − u; tested).
  - By the minimax theorem the minimum of this convex function of the sequence-form continuation is exactly 0. So no context is certified infeasible.
- **No feasible point found (uncertified).** The verdict for a rejected context without a constructive certificate. **None** fall in this class.

**Certificates for all 40 contexts.** The minimum gap lies in [0, U] with U at median 8.0e-11 and maximum 1.7e-5. Every U is the native gap of a representable point, so every context is certified feasible.

**The three contexts rejected after 300 direct steps** (F3: 92.5% accepted). The path is the gap at each of the 301 iterates of F3's direct run. The last column restarts on that context alone (Adam, lr 0.01, 1,000 steps, from the final iterate):

| Context (S7a index, obs, rows) | Final gap | Best on path (step) | Iterates ≤ τ | Last 50 iterates, min–max | Certified feasible point | Continued alone: first step ≤ τ, final gap | Class |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| 8 (888, 59, 18) | 0.0118 | 0.0013 (283) | 176 | 0.0013–0.0160 | 8.5e-11 | 1, 2.4e-4 | optimization failure (feasible certified) |
| 28 (908, 59, 18) | 0.0251 | 0.0069 (180) | 15 | 0.0073–0.0310 | 9.4e-11 | 6, 2.2e-3 | optimization failure (feasible certified) |
| 32 (912, 20, 114) | 0.0217 | 0.0045 (90) | 58 | 0.0076–0.0217 | 5.1e-6 | 3, 1.0e-3 | optimization failure (feasible certified) |

**F3b findings.**
- **The remaining 7.5% are optimization failures of a non-monotone subgradient path,** not objective mismatch and not infeasibility.
  - Each rejected context visited acceptable points (best gaps 0.0013–0.0069) and left them at Adam lr 0.1.
  - Each is accepted within 1–6 steps when continued alone at lr 0.01.
  - The best iterate per context is accepted for all 40 (maximum 0.0069).
- **No context is certified infeasible, or can be:** a certified feasible point of gap ≤ 1.7e-5 exists for every context.

### F3c. Three error sources, kept separate (`f3/f3c.json`; revised for separation)

The three sources answer different questions. Each is measured with the other two held fixed where possible, and against its own exact reference. Where a measurement still mixes sources, it says so. They are not additive terms.

**1. Objective mismatch.**
- **Question.** Does optimizing imitation (KL to the selected target) instead of the exact gap change what is reached?
- **Held fixed:** no network (free logits), and no optimizer in (a) and (c).
- **Exact reference:** the certified gap optimum (F3b), 0 ≤ min ≤ U ≤ 1.7e-5.

Measurements:
- **(a) Optima, a pure objective property.** The imitation optimum (KL 0) is the target itself, with gap ≤ 1.7e-5 (median 2.8e-6), within 1.7e-5 of the gap optimum. **At the optimum there is no mismatch.**
- **(b) Level sets, sufficiency, observed along one optimizer path, so mixed with optimization.** Along one free-logit imitation path (Adam lr 0.05 from uniform):
  - KL 0.030 gives median gap 0.149 (0% accepted);
  - KL 0.0071 gives 0.034 (0%);
  - KL 0.0020 gives 0.0099 (50%);
  - in F3, KL 5.4e-4 gave 100%.

  This shows that this imitation path needs KL ≲ 5e-4 to be accepted. It is not a bound over all policies at that KL; such a worst case was not computed.
- **(c) Level sets, necessity, exact for the points exhibited.** Exactly checked accepted points exist far from the target: 40/40 at mean KL 0.011 (F3d, exact-check stopping) and up to KL 0.33 (F3, from uniform). Acceptance does not require imitation accuracy.

Verdict: the mismatch is in the level sets, not the optima. Low KL suffices only at about 5e-4 on the measured path, and acceptable points exist at much higher KL.

**2. Shared-representation limitations.**
- **Question.** At the same objective (imitation) and the same objective value (KL), does a shared network allocate its error differently from free logits?
- **Not measurable without training:** the representation's capacity (the best gap any shared network could reach). The comparison below is between attained points, the shared network's training result against free logits on one imitation path.
- **Inputs matched as far as the archive allows.** The frozen networks are compared at the inputs they were trained on (teacher-propagated ranges), which removes the belief-drift effect of F2. The archived memorized network was evaluated only with its own propagation, so its gap includes belief drift; by F2 that is small, but not zero.

| Shared network (no training here) | KL to targets | Gap q50, teacher-propagated (own propagation) | Accepted | Free logits at the same KL: step, KL, gap q50 | Accepted |
| --- | ---: | --- | ---: | --- | ---: |
| S7b memorized NNUE (archived, 3,000 full-batch steps on these 40) | 0.00713 | – (0.196) | 0.075 | 164, 0.00712, 0.035 | 0.000 |
| frozen S7b mixed, seed 0 (fixture in its train split) | 0.460 | 0.602 (0.552) | 0.000 | 5, 0.452, 1.672 | 0.000 |
| frozen original, seed 0 | 2.29 | 1.030 (1.024) | 0.025 | none: above the uniform policy's KL (0.654) | – |

Verdict:
- **At equal imitation loss, the shared solutions allocate their error differently from free logits, in both directions.**
  - At the memorization level the shared median gap is 5.6× the free logits', yet it accepts 3 of 40 against 0.
  - At the mixed network's coarse level it is 2.8× lower (teacher-propagated).
- **This is evidence about where the shared training result puts its error, not a capacity limit.** Equal average KL does not fix the error's location: the gap weights rows by reach and best-response sensitivity, and KL weights them uniformly.

**3. Optimization failure.**
- **Question.** Given the objective and free logits, does the optimizer reach what the objective allows?
- **Held fixed:** the objective (exact gap) and free logits.
- **Exact reference:** the certified optimum in [0, U], so the excess lies in [attained − U, attained].

Measurements:
- **Direct path, constant lr 0.1 (F3).** The final excess has median 9.3e-5, q90 0.0087 and maximum 0.025. Three contexts end above τ, each certified feasible and each visited acceptable points before leaving them (F3b).
- **Same objective, decaying lr or exact-check stopping (F3d):** 40/40 accepted, maximum gap 0.0014 or 0.00997.
- **Imitation as its own optimization problem:** attained KL 0.0054 (200 steps) and 0.0011 (600 steps), against an optimum of 0.

Verdict: for free logits, the optimization failure is a step-size artefact, closed by the method alone (F3d).

**F3c findings.**
- **Objective mismatch** lies in the level sets, not the optima: the targets are acceptable, but at the KL a learner reaches (0.007) the imitation path is not.
- **Shared-representation effects** are real but not of fixed sign at matched KL, and the capacity limit is untested.
- **Optimization failure** for free logits is fully resolved by method (F3d).
- **The targets are consistent:** every context is certified feasible (F3b), and no two contexts collide on a network input (F3).
- **What remains open** requires training: whether a shared network trained on the gap itself reaches acceptance.

### F3d. Optimization method alone: every context reaches acceptance (`f3/f3d.json`)

**Setup.** `s7_followup.py f3d` starts from the same point as F3 and F3b: free-logit imitation after 200 steps (KL 0.0054). It keeps the same objective, the mean exact conditional saddle gap with separable per-context logits, and the same Adam and 300 steps. Only the optimization method changes:
- **schedule:** constant lr 0.1 (F3), or cosine-decayed lr 0.1 → 0.001;
- **stopping:** none, or the exact acceptance check used as a per-context stopping rule. A context's logits are frozen at its first iterate with exact gap ≤ τ.

Neither changes the objective or the acceptance test. Final acceptance is by the native exact check.

| Method (same start, objective and steps) | Accepted | Gap q50 | Gap q90 | Gap max | Mean KL to targets | Last context frozen at step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| constant lr 0.1 (F3, reproduced exactly) | 37 / 40 | 9.3e-5 | 0.0087 | 0.025 | 0.089 | – |
| cosine lr 0.1 → 0.001 | **40 / 40** | 2.2e-4 | 5.1e-4 | 0.0014 | 0.077 | – |
| constant lr 0.1, exact-check stopping | **40 / 40** | 0.0093 | 0.0099 | 0.00997 | 0.011 | 56 |
| cosine lr, exact-check stopping | **40 / 40** | 0.0092 | 0.0098 | 0.00997 | 0.011 | 55 |

**F3d findings.**
- **The F3/F3b rejections are closed as an optimization-method result.** With a decaying step size, or with the acceptance check as the stopping rule, all 40 contexts are accepted from the same start under the same objective.
  - The cosine schedule ends at a maximum gap of 0.0014, 7× below τ.
  - Exact-check stopping accepts every context within 56 steps, at a mean KL of only 0.011 from the imitation start.
- **Tests.** The constant schedule reproduces F3's path bitwise, and frozen contexts keep their accepted iterate.
- **Stopping at the first accepted iterate finds acceptable points near the imitation solution** (KL 0.011, against 0.077–0.089 when run to the end). For free logits, a gap-aware correction from an imitation start is short.

### Deferred (CPU constraint) and estimated cost

- **F3 at scale.**
  - A smoothed-BR or LP variant.
  - Training a shared NNUE on a gap-aware objective. This is training, so it is excluded here: hours.
- **F2 on seed 42 and on more contexts.** About 1 minute per 64 contexts.

