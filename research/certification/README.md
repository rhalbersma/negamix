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
| `ld4_movement_audit.py` | v2 §1: sum-form, max-form and local movement bounds against W1; two-seat separability |
| `p2_sensitivity.py` | v2 §5: P2 analyzer for policy exports (run here on teacher snapshots) |
| `ld4_margin_selection.py` | v2 §6: invariant family P*, absolute and relative max-min, max-sum, lexicographic, proximal curve, anchor stability |
| `maxmargin.py`, `ld4_maxmargin.py` | Max-min, max-sum and ball-constrained max-margin equilibrium LPs (D.2) |
