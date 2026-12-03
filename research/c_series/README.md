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
