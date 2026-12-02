<!-- SPDX-License-Identifier: BSL-1.0 -->
# Phase C scripts (research harness only)

`safeguards.py` contains the row rules (raw, half, mono). The scripts that need the
repository's trees run from `training/`, with `PYTHONPATH=$PWD`.

| Script | Purpose | Example |
|---|---|---|
| `c1_user_mproof.py` | M comparator proof, projection identities, zero case, regret step | `python3 c1_user_mproof.py` |
| `c1_invariant.py`, `c1_onestep.py` | invariant under switching, one-step adversary | `python3 c1_invariant.py` |
| `c2_virtual.py` | per-iteration virtual instrumentation on unchanged PDCFR+ | `python3 ../research/pdcfr_audit/phaseC/c2_virtual.py leduc 3000 out.npz` |
| `c3_engine.py`, `c3_run.py` | variants cfr+, dcfr+, pdcfr+, H, M, B, DB; benchmark | `python3 ../research/pdcfr_audit/phaseC/c3_run.py kuhn13 2000 out.json` |
| `c3_clones.py` | cloned-action stress test (multiplicity-weighted) | `python3 c3_clones.py 20000` |
| `c3_fallback_exercise.py`, `c3_witness_exercise.py` | exercise B/DB fallback code paths | `python3 c3_witness_exercise.py` |

Outputs from this audit are in `results/`.
