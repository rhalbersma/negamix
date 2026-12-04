# G5-EQ manifest

- Phase: G5-EQ equilibrium selection and target stability (authorized 2026-12-04); base #139. Policy #132 `8c754ce`.
- Imports g5r, g5rr, g5x, g1 unchanged; S1 and the K8 control regenerated bit-identically (#139, #133).
- Evidence: g5eq_counterexamples_out.txt; g5eq_diag_out.txt/.json; g5eq_reached_detail_out.txt; g5eq_arms_out.txt,
  g5eq_arms_<GAME>.json; g5eq_matched_out.txt.
- Status: complete (Parts A, B, C). Stop after three arms.
- Next command (reproduce): `cd research/c_series/g5eq && nice -n 19 python3 g5eq_counterexamples.py && nice -n 19 python3 g5eq_diag.py && nice -n 19 python3 g5eq_reached_detail.py && nice -n 19 python3 g5eq_arms.py LD4 LP3 && python3 g5eq_matched.py`
