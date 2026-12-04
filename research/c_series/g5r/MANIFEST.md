# G5 reference-algorithm manifest

- Phase: implementation and test of #136 §3 reference algorithms (authorized 2026-12-04); base #136.
- Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`. #88 (g1 DL, g5x Diag, LPResolve) imported unchanged; S1 is a separate class.
- Recipe: G5 balanced-shallow; KP13 T=300, LP3 T=200; A1 seeds rho rng 1, DL rng 7; S0/S1 deterministic.
- Evidence: `g5r_stage1_out.txt`, `g5r_stage1.json`, `g5r_stage2_<GAME>_out.txt`, `g5r_stage2_<GAME>.json` (~25 s, nice 19).
- Status: stage 1 passed; stage 2 improves the depth-limited baseline on LP3 (bound 0.209 -> 0.055). No tuning. Stop.
- Next command (reproduce): `cd research/c_series/g5r && nice -n 19 python3 g5r_reference.py stage1 && nice -n 19 python3 g5r_reference.py stage2 KP13 && nice -n 19 python3 g5r_reference.py stage2 LP3`
