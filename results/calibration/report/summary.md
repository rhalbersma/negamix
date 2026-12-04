# Calibration snapshot

Both seeds passed 32 consecutive evaluated fits per rung below the one-milli gate from A through E for MP, RPS, RPS*, KP3 and KP13. MP and both RPS games pass the degenerate S0 case. The two Kuhn games await the existing native S8 adapter.

The tested 64/16 candidates also passed A through E for the three matrix games. At Phase E they store 30,528 bytes for MP and 31,344 bytes for RPS and RPS*, roughly one-third of the 128/32 weight storage. The measured single-state PyTorch timings are dominated by framework overhead. Native incremental inference timings remain unmeasured.

| Game | First open neural gate | Final scores, seeds 0 / 42 | Work |
| --- | --- | --- | --- |
| LP3 | B | 13.582 / 4.185 mBB/hand | 64 B fits after certified A |
| LP13 | A | 14.871 / 15.621 mBB/hand | 128 total fits, exact-range PV |
| LD6 | A | 25.996 / 25.820 milli-native | 64 total fits |
| Mia | A | 16.057 / 15.253 mBB/hand | 2,560 total Adam steps, exact-range PV, own-strategy |

LP3's Phase A windows peaked at 0.285 and 0.307 mBB/hand. At the Phase B endpoint, seed 0 measured 4.992 mBB/hand with teacher-conditioned beliefs and 13.582 mBB/hand with own-strategy Bayesian beliefs. Seed 42's corresponding scores were 3.307 and 4.185 mBB/hand. These endpoints indicate a larger deployed-context error at the tested work cap, with teacher-conditioned fitting also above the gate.

Mia's additional 512 steps held its frozen autonomous BH teacher and exact-range objective fixed. Own-strategy exploitability moved from 17.478 and 17.864 mBB/hand to the endpoints above. The probe leaves direct deployment above the gate. It supplies no sustained window and does not advance G2 or certify any later phase.

The dashboard certifies G1 against a selected exact reference per game. LP13's native six-optimizer comparison is incomplete. The earlier native benchmark backend does not recognize LP13, and the archived #103 reference provides CFR+ and PDCFR+. No safeguard was activated from a learned improvement estimate. The native S8 configurations and the matched B/BH neural runs remain pending.

The plot shows the primary lineages with both seeds. The CSV and the Pareto data also include the 64/16 matrix runs. The plot clips numerical zero to 1e-12 solely for the log axis.
