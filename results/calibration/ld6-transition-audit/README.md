# LD6 B-to-C transition audit

Scores are in milli-native units. Teacher current and average are exact tabular policies. The three deployment columns evaluate the playing network with teacher-conditioned, own-strategy Bayesian and learned beliefs, respectively.

| Seed | Operation | Teacher current | Teacher average | Teacher-conditioned | Own | Learned |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | B certified | 0.000000 | 0.000000 | 0.489548 | 0.496042 | 0.438872 |
| 0 | C zero updates | 0.000000 | 0.000000 | 0.489548 | 0.496042 | 0.438872 |
| 0 | C proposal inserted | 601.290789 | 0.000000 | 0.489548 | 0.496042 | 0.438872 |
| 0 | C teacher batch | 13.067544 | 3.989449 | 0.569876 | 0.496042 | 0.438872 |
| 0 | C proposal fit only | 13.067544 | 3.989449 | 0.569876 | 0.496042 | 0.438872 |
| 0 | C playing fit | 13.067544 | 3.989449 | 58.684683 | 46.714572 | 56.879035 |
| 0 | B continuation teacher batch | 0.000000 | 0.000000 | 0.489548 | 0.496042 | 0.438872 |
| 0 | B continuation playing fit | 0.000000 | 0.000000 | 0.490583 | 0.487683 | 0.438547 |
| 0 | C exact first injection teacher batch | 0.000000 | 0.000000 | 0.489548 | 0.496042 | 0.438872 |
| 0 | C exact first injection playing fit | 0.000000 | 0.000000 | 0.490583 | 0.487683 | 0.438547 |
| 42 | B certified | 0.000000 | 0.000000 | 0.571599 | 0.579078 | 0.572433 |
| 42 | C zero updates | 0.000000 | 0.000000 | 0.571599 | 0.579078 | 0.572433 |
| 42 | C proposal inserted | 620.747658 | 0.000000 | 0.571599 | 0.579078 | 0.572433 |
| 42 | C teacher batch | 13.060040 | 2.612598 | 0.508466 | 0.579078 | 0.572433 |
| 42 | C proposal fit only | 13.060040 | 2.612598 | 0.508466 | 0.579078 | 0.572433 |
| 42 | C playing fit | 13.060040 | 2.612598 | 116.642074 | 131.647982 | 106.701351 |
| 42 | B continuation teacher batch | 0.000000 | 0.000000 | 0.571599 | 0.579078 | 0.572433 |
| 42 | B continuation playing fit | 0.000000 | 0.000000 | 0.566983 | 0.574697 | 0.568061 |
| 42 | C exact first injection teacher batch | 0.000000 | 0.000000 | 0.571599 | 0.579078 | 0.572433 |
| 42 | C exact first injection playing fit | 0.000000 | 0.000000 | 0.566983 | 0.574697 | 0.568061 |

| Seed | Reach-weighted proposal TV | Max proposal TV | Max reached proposal TV |
| --- | ---: | ---: | ---: |
| 0 | 0.378055 | 0.857430 | 0.857430 |
| 42 | 0.376508 | 0.828576 | 0.828576 |

The proposal comparison uses identical information-set rows, public features and private channels. The proposal head is public-feature conditioned and consumes no belief vector. Reach weights use the certified B current policy and sum exact chance times both realization reaches over each information set.

The audit checks B metric reproduction, equality of all zero-update C scores, and reproduction of the first archived C fit to 1e-12 native units. The C exact-first-injection control uses the B tabular policy as the first input to the teacher, then exercises the regular C proposal and playing fits. Its teacher arrays and playing weights match the B continuation bitwise.

The B checkpoint preserves the dormant proposal weights. They match fresh deterministic initialization in this transition, and proposal Adam state is empty. The playing network, its Adam moments, all four strategic arrays and the lifetime/update clocks are unchanged by the fork. The checkpoint has no serialized RNG state. The audit logs process RNG fingerprints around initialization and restore.

Reproduce with `PYTHONPATH=training python training/audit_ld6_transition.py RUNS B_MATRIX C_MATRIX` after restoring the archive members to their recorded paths. Inputs were read-only. The audit uses at most one standard 17-round teacher batch and one regular fitting cycle per branch and seed.

The first regression is the policy overwrite. The tabular current policy jumps above 600 milli-native immediately, and the next teacher batch damages its current and average policies. The playing network changes only during its fit, when all three deployment scores jump. Proposal-only fitting leaves the playing network and teacher scores unchanged.

One exact first injection isolates the first-update cause and is a one-step control. The proposal trained in that control still has reach-weighted TV 0.370 and 0.375 from the next exact teacher proposal. The control supplies no evidence for a sustained Phase C pass.
