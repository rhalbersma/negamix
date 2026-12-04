# G5 follow-up manifest

- Phase: bounded G5 diagnostics (Arm 1 exact continuation LP, Arm 2 on-policy learning values), authorized 2026-12-04.
- Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`. Base: #133 (`research/g5-selective-schedules`).
- Recipe: G5 balanced-shallow control; seeds rho rng 1, DL rng 7; KP13 T=300, LP3 T=200; K=8; #88 unchanged.
- Evidence: `g5x_arm1_out.txt`, `g5x_arm2_out.txt`, `g5x_arm1.json`, `g5x_arm2.json` (~25 s total, nice 19).
- Status: complete; both diagnostics negative (docs/g5-diagnostics.md §4). No further sweeps.
- Next command (reproduce): `nice -n 19 python3 research/c_series/g5x/g5x_diagnostics.py arm2 arm1`
