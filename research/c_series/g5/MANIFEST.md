# G5 manifest (resumable)

- Phase: G5 selective schedules (#124), conditional on G4 (#131, passed). Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`.
- Source: branch `research/g4-interface-reuse` @ `d415687` + untracked `research/c_series/g5/`.
- Recipe: 8 schedules x {exact, caps (bias+, eps 0.05)} x {KP13 T=300, LP3 T=200, LD4 T=160}; K = 8; seeds: rho rng 1, DL rng 7.
- Cost models: actual and idealized (counterfactual), recorded on the same trajectory.
- Gate checks: NC <= certified bound asserted every round.
- Evidence: `g5_out_<GAME>.txt`, `g5_traces_<GAME>.json` (one per game).
- Status: complete; note docs/g5-selective-schedules.md. Outstanding: H-G5a/b (need authorization).
- Next command: `nice -n 19 python3 research/c_series/g5/g5_selective_schedules.py <GAME> > research/c_series/g5/g5_out_<GAME>.txt`
