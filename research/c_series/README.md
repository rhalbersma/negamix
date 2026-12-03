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
