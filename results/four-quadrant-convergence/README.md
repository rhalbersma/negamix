# Four-quadrant convergence and stability

Each neural cell lists the worst exploitability over the final 32 fits for seeds 0 / 42. Values use µ in the smaller games and mBB per hand in Leduc. The exact columns give the first round below 1 µ. ✓ denotes a sustained pass.

| Game | Q1 exact | Q2 exact | Q3 sparse | Q4 sparse | Q3 joint | Q4 joint | Q3 sparse 512 | Q4 sparse 512 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MP | Pass at 0 | Pass at 0 | 26.1 open / 39.8 open | 26.1 open / 39.8 open | 9.82 lost / 1.83 lost | pending / pending | 0.116 ✓ / 0.00753 ✓ | 0.116 ✓ / 0.00753 ✓ |
| RPS | Pass at 0 | Pass at 0 | 22.7 open / 19.1 open | 22.7 open / 19.1 open | pending / pending | pending / pending | 0.00476 ✓ / pending | 0.00476 ✓ / pending |
| RPS* | Pass at 61 | Pass at 61 | 6.29 open / 6.94 open | 6.29 open / 6.94 open | pending / pending | pending / pending | pending / pending | pending / pending |
| KP3 | Pass at 70 | Pass at 70 | 49.8 open / 20.5 open | 49.8 open / 20.5 open | pending / pending | pending / pending | pending / pending | pending / pending |
| KP13 | Pass at 64 | Pass at 64 | 19.1 open / 36.5 open | 45.2 open / pending | pending / pending | pending / pending | pending / pending | pending / pending |
| Leduc | Pass at 10,837 | Pass at 10,837 | 0.266 ✓ / 0.289 ✓ | pending / pending | 0.544 ✓ / 0.395 ✓ | 0.54 ✓ / pending | — | — |

## Stability

Endurance is gated. The first outstanding criterion is `accuracy gate remains open for q3/rps-42`.

[Rounds plot](convergence-rounds.png) · [Wall-clock plot](convergence-seconds.png) · [Matched-budget observations](matched-budgets.json) · [Trace summaries](summary.json) · [Topology comparison](trajectory-parity.json) · [Method](../../docs/four-quadrant-convergence.md)
