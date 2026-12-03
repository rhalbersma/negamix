<!-- SPDX-License-Identifier: BSL-1.0 -->
# C-series research scripts (mathematical research only)

Every script here is stacked on #88 and uses `research/pdcfr_audit/phaseC/safeguards.py`.

* `c4/c4_verify.py`: guarded PDCFR+ under approximate counterfactual feedback (see
  `docs/c4-approximate-feedback.md`). Run it from `training/`:

      PYTHONPATH=$PWD python3 ../research/c_series/c4/c4_verify.py kuhn 1500 CB iid 0.05

  The guards are B, BH, CB and M. The error models are none, iid, biased, adversarial,
  targeted and reverse.
* `c4/sweep.sh`: regenerates `c4/sweep.jsonl`. `c4/sweep_table.md` is the derived table.
* `c5/c5_shift.py`: endogenous belief shift (see `docs/c5-endogenous-shift.md`). It contains
  the Lemma 1 audit, the zero-reach entry-deterrence counterexample, the interior Lipschitz
  amplification example and the typed-robust control. Standalone numpy; run
  `python3 research/c_series/c5/c5_shift.py`.
* `c5/c5_part2.py`: checks for `docs/c5-search-audit.md`: the range-drift lemma, substitution order
  dependence (sub- and super-additive), the continuity classes, compositional caps and the typed
  substitution step.
* `c5/cfrd_alternation.py`: own-solve versus cross accumulation in a minimal alternating CFR-D cut
  (§6.2).
* `c5/c5_cross.py`: follow-up 1 (see `docs/c5-followups.md` §1). Fixture G2 compares own, cross,
  shared and shared-cross accumulation with exact LP continuation solves. It checks the certificate
  with the exact mismatch Δ and the alternation identity. Optional arguments are T values; output is
  in `c5/c5_cross_out.txt` (about 90 s).
* `c5/c5_caps.py`: follow-ups 2 and 3 (§2 and §3). Fixture S(4) covers trunk margins (exactness,
  super-additive pairs, budget allocation, drift under trunk change), nested compositional caps with
  sublinear envelopes, and acceptance without visiting certified descendants. Output is in
  `c5/c5_caps_out.txt` (about 7 s).
* `c5/c5_proposal.py`: external replacement of the current policy (see
  `docs/c5-proposal-replacement.md`). A 6×6 matrix fixture compares the shadow, played and state
  mechanisms under finite and persistent proposal error, with the ledger guard and diminishing
  mixing. Output is in `c5/c5_proposal_out.txt` (about 5 s).
* `c5/c5_alternation.py`: alternating PDCFR+ with Played insertions and shared-cross accumulation
  (see `docs/c5-alternation-played.md`). It covers the trunk alternation decomposition on G2 and the
  collapse-cost bound with insertion terms in the #88 recurrence. Output is in
  `c5/c5_alternation_out.txt` (about 11 s).
* `c5/c5_supervision.py`: conditioning-aware supervision (see `docs/c5-supervision.md`). It covers
  inverse-mass sensitivity, gradient perturbation under uniform versus realization cross-entropy,
  optimizer stability and the double-well counterexample, fixture W4 (six weightings), and the
  admission metric. Output is in `c5/c5_supervision_out.txt` (about 3 s).
* `c5/c5_adam.py`: finite-step Adam sensitivity (see `docs/c5-adam-sensitivity.md`). Covers the
  exclusive-coordinate and CReLU channel, tangent versus bounds, clipping, basin switching and
  shared heads (< 1 s).
* `c5/c5_realized.py`: the realized-improvement guard (see `docs/c5-realized-guard.md`). Covers the
  mixed-schedule identity on matrix games and the G2 subgame trunk (about 27 s).
* `c5/c5_constrained.py`: strategically constrained supervision (see
  `docs/c5-constrained-supervision.md`). Covers the S_str and S_pd certificates, the W4(a) family,
  nested W5 and range changes (about 27 s).
* The theorem ledger and fixture index are in `docs/c5-theorem-ledger.md`.
* `c5/c5_unified.py`: Track 1 unified optimizer (see `docs/c5-unified-optimizer.md`). Compares
  sim, alt, H, B, BH, R and B+R at matched work on matrix games and G2, with proposals and carried
  state (about 45 s).
* `c5/c5_anytime.py`: Track 2 anytime constrained fitting (see `docs/c5-anytime-fitting.md`). W6
  with CReLU, a value head, carried Adam, a moving teacher and an infeasible phase; six controllers,
  six optimizer variants and three gates (about 65 s).
* `c5/c5_incremental.py`: Track 3 incremental verification cost (see `docs/c5-procedural-spd.md`).
  Families A and B on T(4), T(6) and T(8) (about 60 s).
* The end-to-end model is in `docs/c5-learning-controller.md`.
* `c5/c5_projection.py`: realization-weighted projection (see `docs/c5-realization-projection.md`).
  Covers the dilated Bregman identity, the Pinsker-dilated bound, success and failure, the weighting
  geometry and value conditioning (about 15 s).
* `c5/c5_rates.py`: rate audit of the R-PDCFR+ ledger and the zero-mass charge (< 1 s).
* `c5/c5_spd_audit.py`: S_pd audit (augmented single pass vs enumeration, ordering, screen,
  single-layer exactness) and the joint-improvement example (see `docs/c5-frontier-certificates.md`,
  about 10 s).
* The default architecture is in `docs/c5-default-architecture.md`.
* `c5/c5_transaction.py`: compositional search transactions (see `docs/c5-search-transactions.md`).
  Covers decomposition exactness, the joint transaction, omitted assumptions, additive composition,
  deepening and margins, and the perfect-information alpha-beta interval check (about 2 s).
* `c5/c5_info.py`: information versus certificate deterioration (see
  `docs/c5-information-allocation.md`). Covers the range-change and VOI bounds and E1–E4 (< 1 s).
* `c5/c5_efg.py`: exact sequence-form engine for RPS+, RPS*, Kuhn with n cards and Leduc, with LP gadgets.
* `c5/c5_safe.py`: safe blueprint improvement (see `docs/c5-safe-blueprint-improvement.md`). Covers RPS+/RPS*,
  Kuhn gadgets, gift splitting, multi-valued frontiers and constraint generation, anytime acceptance, and nested
  re-solving (about 11 s).
* `c5/c5_audit2.py`: audit counterexamples: closure, selective sufficiency, stagnation, perfect information and VOI
  (about 3 s).
* `c5/c5_proc.py`: procedural augmented-game search (see `docs/c5-procedural-frontier.md`). Covers CFR+ / PDCFR+ /
  R-PDCFR+ parity with the LP, mixture realization, incremental generation schedules and warm starts, both-player
  pricing, and the static-relevance counterexample (about 8 min in Python; use the work counters, not timings).
* `c5/c5_warm.py`: exact CFR / RM+ / CFR+ / DCFR / PDCFR+ core with injectable state; strategy-based warm starts,
  weight sweeps, and regret transport (payoff, range, added action, expansion). See
  `docs/c5-strategy-warm-start.md` and `docs/c5-regret-transport.md` (about 10 s).
* `c5/c5_prune.py`: best-response pruning reproduction, clipping and prediction counterexamples, permanent-pruning
  fairness, and portfolio exclusion. See `docs/c5-strategic-pruning.md` (about 2 min).
* `c5/c5_pred_prune.py`: Brown's negative-regret retention for CFR+ / PDCFR+ / R-PDCFR+. Covers exact unpruned parity,
  reactivation events, the P0–P8 pruning matrix, certificates under pruning, transactional rollback, stale state, and
  F92/F94 (see `docs/c5-predictive-regret-pruning.md`; about 8 min).
* `c5/c5_budget.py`: weighted-domain deadlines, certified pruning budgets at longer horizons, and the
  signed-predictive-DCFR decomposition (see `docs/c5-pruning-budgets.md`; about 25 min).
**C5 / S10 is closed at `f40bd78`** (`docs/c5-s10-closure.md`). S11 adaptive prediction is deferred
(`docs/s11-adaptive-prediction.md`).

* `c5/c5_adapt.py`: F107/F110, nonzero initialization of the #88 recurrence, and the prediction mechanism with fixed
  and least-squares-adaptive coefficient λ (see `docs/c5-initialization-and-prediction.md`; about 2 min).
