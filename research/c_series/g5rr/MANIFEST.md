# G5-R manifest

- Phase: G5-R consolidation (authorized 2026-12-04); base #137. Policy AGENTS.md / CLAUDE.md at #132 `8c754ce`.
- Imports g5r (#137), g5x, g1 (#88 DL) unchanged. Codex LD4 reference read-only: `git archive 970bc35 training` into a
  read-only directory, path via CODEX_TRAINING (default /home/claude/codex_ld4/training).
- Recipe: LP3 T=200 seed 42 (S0, S1, A1); LD4 T=160 seed 42 (full#88, S0, S1, A1) balanced-shallow (fewer than 2 bids).
- Evidence: g5rr_LP3_out.txt/.json, g5rr_LD4_out.txt/.json, g5rr_constants_out.txt.
- Status: complete; theory in docs/g5r-consolidation.md Part A; numerics Part B. Stop.
- Next command (reproduce): `git archive 970bc35 training | tar -x -C <dir>; CODEX_TRAINING=<dir>/training nice -n 19 python3 research/c_series/g5rr/g5rr_numerics.py LP3 && ... LD4`
