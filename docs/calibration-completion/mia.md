<!-- SPDX-License-Identifier: BSL-1.0 -->
# Mia calibration completion

**Gate.** Strict paired seeds 0 and 42. A phase passes when 32 consecutive fits are below 1 mBB/hand in every gated context.

## Status

| Phase | Seed 0 | Seed 42 | Recipe |
|---|---|---|---|
| A | certified, fits 16,512–20,480 (max 0.702 / 0.699) | certified (max 0.553 / 0.562) | occupancy lineage, LR ×0.25 |
| B | certified, fits 5–36 (max tc 0.998 / own 0.976) | certified, fits 14–45 (max 0.925 / 0.86) | `mia-completion-v1b` (teacher burn-in 1,024 rounds) |
| C | **blocked**: learned context | **blocked** | `mia-completion-v1` |
| D, E | not started | not started | |

- In B, the learned context (not gated) was about 55 mBB for seed 0 and 114 mBB for seed 42.
- `B-v1-cold` (no burn-in) failed at 96 mBB in one fit and is archived.

## Phase C diagnosis (`results/calibration/completion/mia/C-diag/`)

**Setup.**
- Every arm reads copies of the B-certified checkpoints. The sha256 values are in `parents.sha256`.
- The gate and the context schedule are unchanged.
- There is no capacity change.

**Architecture.**
- The belief prediction comes from a separate linear head, `belief`, with 2,730 parameters.
- That head sits on the trunk (`transform`, `shared`), which the policy also uses.
- C/D/E already detach the head's input from the trunk.

**Arm 1: belief error.** Learned beliefs are compared with exact Bayes beliefs of the network's own policy (`arm13-*.json`).

| | seed 0 | seed 42 |
|---|---|---|
| Total-variation distance (TV), occupancy-weighted (entry reach × public mass) | 0.301 | 0.292 |
| TV, counterfactual-weighted (local public mass) | 0.284 | 0.275 |
| KL, occupancy-weighted | 0.57 | 0.57 |
| Rare states (occupancy < 1e-4, 1,047 rows): mean TV / max TV | 0.60 / 0.96 | 0.60 / 0.96 |
| Common states (399 rows): mean TV | 0.55 | 0.55 |

- Errors against the teacher's beliefs are the same to three digits.
- The head is effectively untrained, and the error is not confined to rare states.
- **Where the exploitability sits.** Substituting exact beliefs into one Markov state at a time:
  - The root state (−1, 3), with occupancy 1, removes 26.7 of 54.6 mBB (seed 0) and 39.2 of 113.9 mBB (seed 42).
  - The next states are the high-claim states (12–13, 2–3), at 3–11 mBB each.
  - So the exploitability is carried by high-occupancy states, not by rare ones.

**Arm 2: belief-only training** (`arm2/`). Policy, value and trunk are frozen; only the head is fitted, with Adam at learning rate 2e-3.
- Learned context over 4,096 steps:
  - seed 0: 54.6 → 28.9;
  - seed 42: 113.9 → 32.1.
- It keeps falling slowly but stays far above the gate. A linear head on frozen features does not restore the learned context in a C-sized budget.
- Unfreezing the trunk (seed 0, learning rate 5e-4) destroyed the policy: teacher, own and learned all went above 800 mBB.
- This reproduces LP13's belief study, where belief KL through the shared trunk displaced the policy by 20–99 mBB.

**Arm 3: interpolation.** Beliefs are b = (1−λ)·exact + λ·learned, on the same weights.

| λ | 0 | .25 | .5 | .75 | 1 |
|---|---|---|---|---|---|
| seed 0 | 0.66 | 18.5 | 32.8 | 43.7 | 54.6 |
| seed 42 | 0.54 | 32.1 | 60.8 | 87.7 | 113.9 |

- Exploitability rises almost linearly in λ.
- The policy is well calibrated only on exact beliefs. Even a 25% mix of the learned belief costs 18–32 mBB, so the policy is not robust to belief error.

**Arm 4: learned-range policy supervision** (`C-lp1/`, recipe `mia-completion-v1-lp1`). This is LD4 C-lp1 (360f323) / D-lp4 (78228f6), one factor on top of C v1: an added policy KL under the belief head's own ranges, with the same weights and coefficient × 1.

| fit | seed 0 tc / own / learned | seed 42 tc / own / learned |
|---|---|---|
| 1 | 12.9 / 12.8 / 22.5 | 71.6 / 71.6 / 40.3 |
| 14 | 3.98 / 3.99 / 3.94 | 9.91 / 9.93 / 9.41 |
| 44 | 2.03 / 2.06 / 1.80 | 1.77 / 1.77 / 2.89 |
| 96 | 0.977 / 0.977 / 1.088 | 0.963 / 0.960 / 1.309 |

- **Not certified within 96 fits**: no fit is below 1 on all three contexts. The worst value over the last 32 fits is 1.39 (seed 0) and 1.87 (seed 42).
- All three contexts are still falling monotonically.
- **The repair works.** The learned context falls from 55 to 1.1 mBB (seed 0) and from 114 to 1.3 mBB (seed 42). It tracks teacher/own within about 0.3 mBB.
- **Cost:** a transient break of the certified teacher/own contexts in the first fits, up to 12.9 mBB (seed 0) and 71.6 mBB (seed 42). The learned-range gradient goes through the shared trunk into the strategic head.
- The resume checkpoints are archived, so the arm can be continued with the same recipe.

**Arm 5: LP13 comparison.** Sources: #122 and the #105 comments.
- LP13's SoG-PV B/C never supervised belief. Its learned context sat at 59–70 mBB through B and C.
- LP13 gated only teacher and own in B/C. It certified learned only in D, where the policy loss is applied at learned ranges.
- LP3 gated all three contexts from B onward.
- Mia B/C reproduces LP13 exactly: no belief or learned-range objective before C, learned at 55–114 mBB.

## Conclusion

**The cause is a missing training objective, which is a generic recipe defect, not a wrong phase requirement.**

1. The learned context fails because no loss ever asks the policy to be good at learned ranges.
   - Belief KL alone (arms 2 and 5) leaves the belief error large.
   - Arm 3 shows the policy cannot tolerate belief error.
   - Adding a policy loss at learned ranges (arm 4) moves learned from 55/114 to about 1.1/1.3 mBB in 96 fits, on both seeds, and on a second game after LD4.
2. In LP13, D-only gating worked because D happens to be the first phase that adds this objective. The phase requirement was satisfied by accident, not by design.
3. "Gate learned only from D" would therefore fix the symptom for Mia, but it would hide the same defect in every game whose B/C lacks the term.

**Recommendation (for the coordinator; no schedule change made).**
- Make the learned-range policy term part of the generic recipe from the first phase that gates the learned context. Version it, for example `-lp1`.
- To avoid the transient break of the certified contexts, two options to evaluate as separate arms:
  - introduce the term already in B, while the trunk learning rate is larger;
  - or ramp λ from 0 to 1.
- Either way, keep the C gate and schedule as they are. The immediate option within the current protocol is to continue `C-lp1` from its archived resume checkpoints (same recipe, more fits), since all three contexts are still descending.

## Phase C certified: `mia-completion-v1-lp1` (both seeds, one recipe)

C-lp1 was continued from its fit-96 resume checkpoints with the same recipe.

| seed | window | max teacher / own / learned (mBB/hand) | Adam step |
|---|---|---|---|
| 0 | fits 110–141 | 0.910 / 0.905 / 0.974 | 43,136 |
| 42 | fits 164–195 | 0.760 / 0.734 / 0.965 | 51,200 |

The checkpoints are `C-diag/C-lp1/{0,42}/certified.pt.gz`.

**C-lp-ramp arm** (lp weight ramped 0→1 over 32 fits, fresh B copies).
- The ramp reduces the early break of the teacher/own contexts but does not remove it. The maximum over fits 1–32 is:
  - seed 0: 2.93, against 12.9 without the ramp;
  - seed 42: 11.3, against 71.6 without the ramp.
- At fit 99 its 32-fit window maxima were 1.15 (seed 0) and 1.58 (seed 42). It had not certified, so C-lp1 is the selected recipe.
- The ramp run is kept running as a comparison.

D is continued with the lp term at weight 1 (`mia-completion-v1-lp1`, D phase).

## Phase D certified: `mia-completion-v1-lp1` (both seeds)

| seed | window | max teacher / own / learned |
|---|---|---|
| 0 | fits 258–289 | 0.995 / 0.987 / 0.425 |
| 42 | fits 47–78 | 0.985 / 0.971 / 0.526 |

- Seed 0 hovered at about 1.0 in teacher/own (learned ≈ 0.4) and descended slowly to pass.
- The lp weight was not raised: the binding contexts were teacher/own, which the lp term does not target.

## Phase E certified: `mia-completion-v1-lp1` (both seeds)

| seed | window | max teacher / own / learned | Adam step |
|---|---|---|---|
| 0 | fits 1–32 | 0.963 / 0.954 / 0.437 | 84,224 |
| 42 | fits 1–32 | 0.992 / 0.977 / 0.498 | 65,280 |

**Mia A→E is certified on both seeds.**
- A: occupancy lineage with LR ×0.25.
- B: `v1b`.
- C/D/E: `v1-lp1`.
