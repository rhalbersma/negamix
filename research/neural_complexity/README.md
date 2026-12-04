<!-- SPDX-License-Identifier: BSL-1.0 -->
# Neural representation complexity: exact LD4 fixtures

These fixtures support `docs/neural-representation-complexity.md`. They are self-contained (NumPy and SciPy only), run single-threaded, and perform no training.

| Script | What it computes | Note section |
|---|---|---|
| `ld4_exploiter_weights.py` | For each information set: realization weight vs exploiter weight; BR-face reach; exact single-infoset exploitability sensitivity; the Lemma W1 bound check | §3.1, §3.4 |
| `ld4_deterrence_margins.py` | For each (public state, opponent die): steering margin M, team bound T, opponent reach. These are the binding-rare counts | §3.2–3.4 |
| `ld4_public_worst.py` | Exact worst pure deviation at a public state, with its realization-weighted KL cost (the Corollary R witness) | §3.4 |

Teachers are the hash-pinned archives on `claude/calibration-ld4` (see `MANIFEST.json`). The LP archive has no row groups, so pass `--groups` with the PDCFR+ archive, which uses the same generic row order.
