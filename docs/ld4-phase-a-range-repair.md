# LD4 Phase A range-transfer repair

The experiment starts at #128 commit `970bc356` with the archived seed-0 network, both Adam optimizers, and the 265-round frozen teacher. The seed-42 checkpoint and its existing passing window are retained. The architecture is 256/64. Each scheduled fit adds 128 playing Adam steps at the existing schedule, with zero strategic or proposal updates.

## Independent observation-1 audit

The public history is ReBeL bid ID [0]. Direct enumeration multiplies the initial 1/16 chance per hand pair by each seat's realization reach along the path. Since only the bidder has acted, the challenge player's range stays uniform. The bidder's posterior is [0.268717, 0.225080, 0.238652, 0.267551] for the teacher and [0.135222, 0.123349, 0.119574, 0.621855] under the network's play. Total public reaches are 4.57274e-5 and 8.82052e-5. The joint posterior TV is 0.354304. The direct computation agrees with the production log-space ranges and posterior within 2e-15, including an artificial zero-reach type and a completely impossible bid. An impossible bid gets zero joint mass and an undefined bidder range. A still-defined responder marginal stays uniform. The discrepancy at the real state follows from changed policy likelihoods.

The audit stores the 4-by-4 posterior arrays, reach vectors and policy readouts in all three contexts from the same weights. It also stores independently enumerated conditional Q, absolute CFV and counterfactual mass for every private type and legal action, under frozen teacher continuation and the two entry beliefs. The direct conditional Q agrees with the production full-game target computation. The counterfactual mass at this state is the bidder's reach summed over its four dice, divided by 16 for each responder type. Evaluations use the independent sequence-form best response on the complete fixed profile, with an additional full-tree evaluator differential on every fit.

## Matched screen

A preserves the original objective. B keeps all original teacher-range rows and adds four acting policy rows and eight typed value rows under the fixed, independently reconstructed own ranges at observation 1. Its added labels are the original teacher's policy and conditional values. C uses exactly the same own-range input and adds a one-step greedy response under that input. Its action values hold the perturbed full-game teacher fixed below the observation. C's typed value labels come from playing that local quantal-perturbed response and then the original continuation. A conditional best response for these ranges asks a different question from the global best-response evaluator.

Both targeted arms retain the original fixed normalization of 1,024 policy rows and 2,048 value rows, with no change to the belief objective. Each extra weighted component has 0.390625% as many rows as the original head. At initialization, the shared-gradient norm from the extra loss is about 70× the base gradient for B and 507× for C, despite that small nominal row fraction. By fit 8 the base/extra cosines are -0.996 and -0.998. The targeted and baseline losses exert opposing gradients at their reached compromise. The observations compare weighted signals on the concatenated shared and strategic layers and do not claim a capacity lower bound.

| Control at 1,024 added Adam steps | Teacher-conditioned | Own-Bayesian | Learned-belief | Public-state examples | Fit and evaluation seconds |
|---|---:|---:|---:|---:|---:|
| A, unchanged continuation | 0.444 | 12.863 | 0.444 | 262,144 | 11.4 |
| B, original labels at two ranges | 0.444 | 0.443 | 0.445 | 263,168 | 12.2 |
| C, recomputed own-range targets | 148.838 | 146.534 | 148.848 | 263,168 | 11.6 |

Exploitability is in milli-native. Only B passed the endpoint screen. In C, the local maximum conditional regret across private ranks under the actual own posterior is 0.156 native, lower than B's 0.459, while whole-game exploitability is much higher. Directly grafting C's greedy local target at observation 1 into the archived policy scores around 343.89 milli-native with the remainder held fixed. Grafting the original teacher rows into C's trained own-Bayesian policy instead brings it to 0.494 milli-native. This identifies a global strategic target mismatch in C before any neural projection. B's own posterior still assigns 60.22% to the bidder's wild face at its passing checkpoint, versus 62.19% at entry. The repaired policy succeeds under continued input shift and there is no evidence that larger width is required for this failure.

The logs record the per-type policies, TV to the teacher target, same-network belief-input sensitivity, conditional and absolute counterfactual regret, policy TV away from the target state, and whole-game exploitability with that state anchored. At B fit 37 the largest external-row TV was 0.08266 in own-Bayesian play and below 0.001 in teacher-conditioned and learned-belief play. Anchoring the target state leaves the own-Bayesian score unchanged to displayed precision at 0.353 milli-native.

## Paired Phase A gate

B passes 32 consecutive repair fits, 6–37 inclusive, on seed 0. Endpoint teacher/own/learned scores are 0.351310 / 0.352880 / 0.352566, maxima 0.784392 / 0.459015 / 0.789841 and medians 0.405482 / 0.406881 / 0.406090 milli-native. This used 4,736 additional Adam steps, 1,217,152 public-state examples and 60.4 seconds in the recorded fit/evaluation loop. Seed 42 retains its original 32-fit window at fits 269–300. Both endpoint checkpoint replays reproduce independent evaluation bit for bit.

The selected predecessor for Phase B is a versioned pair. Seed 0 uses the targeted dual-range repair and seed 42 uses the original checkpoint. The original unmodified recipe's seed-0 failure remains archived. Phase B is eligible with the selected pair and has no evaluation in this PR increment.

## Reproduction

Restore the three byte-verified inputs from the archived LD4 calibration under names `start.pt.gz`, `teacher.npz` and `seed42.pt.gz`. The latter pairs with `seed42-fits.jsonl.gz`. Use the source in this PR and one Torch thread for each process.

```bash
PYTHONPATH=training python training/repair_ld4_a.py WORK audit
PYTHONPATH=training python training/repair_ld4_a.py WORK A --fits 8
PYTHONPATH=training python training/repair_ld4_a.py WORK B --fits 8
PYTHONPATH=training python training/repair_ld4_a.py WORK C --fits 8
PYTHONPATH=training python training/repair_ld4_a.py WORK B --fits 40
PYTHONPATH=training python training/repair_ld4_a.py WORK B --replay
PYTHONPATH=training python training/verify_ld4_paired.py WORK
```

The continuation stops at the first qualifying 32-fit window. The PR contains the exact-byte checkpoint from each screen endpoint, the selected pair's hashes, and the raw trace through the sustained repair.
