# G5-EQ2 manifest

- Phase: G5-EQ2 mathematical follow-up (authorized 2026-12-04); base #142. Policy #132 `8c754ce`.
- Fixtures only (no sweep): exact enumerations and exact LP checks at fixed LD4 PBS (random seeds 0-2; #139 S1
  trajectory t = 1, 40, 160, regenerated bit-identically via #142's recorder).
- Evidence: g5eq2_*_out.txt (fixtures, tieclasses, random_pbs, tolerance, exact_br, sharpness(+json), frontier, kink, kink_pairs).
- Status: complete; conclusions posted to the L-series (#140). Stop.
- Next command (reproduce): `cd research/c_series/g5eq2 && for f in fixtures tieclasses random_pbs tolerance exact_br sharpness frontier kink kink_pairs; do nice -n 19 python3 g5eq2_$f.py; done`
