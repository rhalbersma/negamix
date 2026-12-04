# Negamix certification dashboard

Base records at `0f47f46e60c398bcbc6e97f185f1cbeda9dd06c2`, with the current neural calibration applied.

| Game | G0 | G1 | A | B | C | D | E | S0 |
|---|---|---|---|---|---|---|---|---|
| MP | Certified | Certified | Certified | Certified | Certified | Certified | Certified | Not applicable |
| RPS | Certified | Certified | Certified | Certified | Certified | Certified | Certified | Not applicable |
| RPS* | Certified | Certified | Certified | Certified | Certified | Certified | Certified | Not applicable |
| KP3 | Certified | Certified | Certified | Certified | Certified | Certified | Certified | Certified |
| KP13 | Certified | Certified | Certified | Certified | Certified | Certified | Certified | Certified |
| LP3 | Certified | Certified | Certified | Certified | Certified | Certified | Certified | Pending evaluation |
| LP13 | Certified | Certified | Certified | Certified | Certified | Certified | Certified | Pending evaluation |
| LD6 | Certified | Certified | Certified | Certified | Certified | Certified | Certified | Pending evaluation |
| Mia | Certified | Certified | Failed gate | Blocked | Blocked | Blocked | Blocked | Blocked |
| LD4 | Certified | Certified | Certified | Certified | Failed gate | Blocked | Blocked | Pending evaluation |

G0 validates implementation and parity. G1 validates the exact reference. A–E cover frozen teacher, moving teacher, separate proposals, belief consumption and autonomous policy proposals.

S0 certifies native CPU deployment at a versioned per-decision work and time budget. MP, RPS and RPS* are degenerate search cases. KP3 and KP13 are certified for PDCFR+ root mode, with a separate gate for continual resolving. [Native S0 evidence](../native-root-s0/report.md)

LD6 C–E certify the tiny-admission recipe at α = 1/4096. [LD6 report](../dice/ld6/report.md)

Mia uses the independent whole-game evaluator. [Mia Phase A report](../dice/mia/A/report.md)

LP13 B–E entries link to Claude Code’s separate certification. B and C certify explicit ranges. D and E additionally certify learned beliefs. [LP13 evidence](https://github.com/rhalbersma/negamix/pull/122)

Certified neural phases across ten games: 42/50.

See [LD4 phase evidence](matrix.json).