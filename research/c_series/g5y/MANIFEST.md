# G5 factorial manifest

- Phase: fourth factorial cell (on-policy learning x exact LP continuation), authorized 2026-12-04; base #134.
- Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`. Imports `research/c_series/g5x/g5x_diagnostics.py` unchanged.
- Recipe: G5 balanced-shallow; seeds rho rng 1, DL rng 7; KP13 T=300, LP3 T=200; K=8; #88 unchanged.
- Evidence: `g5y_out.txt`, `g5y_factorial.json` (~30 s, nice 19). Cells 1-3 reproduce #134.
- Status: complete; negative (docs/g5-factorial.md). Half-step re-solve derived only (§5), not run.
- Next command (reproduce): `nice -n 19 python3 research/c_series/g5y/g5y_factorial.py`
