<!-- SPDX-License-Identifier: BSL-1.0 -->
# Directional strategic certification: fixtures

These fixtures support `docs/directional-strategic-certification.md`. They use NumPy and SciPy only, run single-threaded, and do no neural training. The teachers are tabular CFR+ or the hash-pinned archives listed in `MANIFEST.json`.

| file | content |
|---|---|
| `efg.py` | Sequence-form toolkit: rules for Matrix, Kuhn, Leduc and LD4; history tree; tabular CFR+; best responses; forced best responses; deterrence margins |
| `certify.py` | Signed difference recursion (A.1); frontier bounds; influences; decoupled values; W1 |
| `ld4_certificates.py` | A/B/C fixture on the LD4 C–E teacher: exactness, the bound ordering, depth-limited and coupled/decoupled certificates, selective expansion |
| `counterexamples.py` | CE-1 to CE-5, exact rationals |
| `p1_margins.py` | Cross-game margin census (D.1) |
| `maxmargin.py`, `ld4_maxmargin.py` | Max-min, max-sum and ball-constrained max-margin equilibrium LPs (D.2) |
