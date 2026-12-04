# G5 staleness manifest

- Phase: S_t / R_t measurement on the exact-LP trajectories of #134/#135 (authorized 2026-12-04); base #135.
- Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`. Imports g5x and g5y unchanged; trajectories verified identical.
- Recipe: KP13 T=300, LP3 T=200; seeds rho rng 1, DL rng 7; #88 unchanged; diagnostic LP is a separate instance.
- Evidence: `g5z_out.txt`, `g5z_staleness.json` (~10 s, nice 19).
- Status: complete. Reference algorithm specified in docs/g5-staleness.md §3 (not implemented). Stop.
- Next command (reproduce): `nice -n 19 python3 research/c_series/g5z/g5z_staleness.py`
