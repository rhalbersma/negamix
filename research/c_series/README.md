<!-- SPDX-License-Identifier: BSL-1.0 -->
# C-series research scripts (mathematical research only)

Every script here is stacked on #88 and uses `research/pdcfr_audit/phaseC/safeguards.py`.

* `c4/c4_verify.py`: guarded PDCFR+ under approximate counterfactual feedback (see
  `docs/c4-approximate-feedback.md`). Run it from `training/`:

      PYTHONPATH=$PWD python3 ../research/c_series/c4/c4_verify.py kuhn 1500 CB iid 0.05

  The guards are B, BH, CB and M. The error models are none, iid, biased, adversarial,
  targeted and reverse.
* `c4/sweep.sh`: regenerates `c4/sweep.jsonl`. `c4/sweep_table.md` is the derived table.
