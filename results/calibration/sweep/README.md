# Fixed-capacity sweep

The paired LP3 frozen Phase B diagnostic passed at fits 130 and 95, with 32 consecutive evaluated fits per seed below 1 mBB/hand in all deployment contexts. It holds the teacher that was active at the failed Phase B endpoint. This demonstrates that the existing width can fit that snapshot with more Adam work. The moving-teacher Phase B gate remains open. A matched change in the Adam-step/CFR-round ratio is the next tracking control if moving Phase B resumes.

| Game and seed | Cumulative playing Adam steps | Endpoint | Window max | Window median | Context at window max |
|---|---:|---:|---:|---:|---|
| LP3 frozen B · 0 | 90,368 | 0.520 | 0.972 | 0.533 | Own-strategy Bayesian |
| LP3 frozen B · 42 | 85,888 | 0.672 | 0.993 | 0.773 | Learned beliefs |
| LP13 A · 0 | 40,960 | 7.214 | 7.494 | 7.353 | Own-strategy Bayesian |
| LP13 A · 42 | 40,960 | 5.719 | 6.014 | 5.865 | Own-strategy Bayesian |
| LD6 A · 0 | 20,480 | 3.035 | 5.344 | 3.826 | Own-strategy Bayesian |
| LD6 A · 42 | 20,480 | 1.537 | 3.070 | 2.140 | Own-strategy Bayesian |
| Mia A · 0 | 16,384 | 4.803 | 8.452 | 5.830 | Own-strategy Bayesian |
| Mia A · 42 | 16,384 | 5.438 | 7.916 | 7.762 | Own-strategy Bayesian |

Poker and Mia are in mBB/hand. LD6 is in milli-native units. For each checkpoint the report first takes the largest applicable deployment score. The endpoint, maximum and median summarize that series. Mia's figures come from three scheduled independent exact evaluations per seed. They carry no sustained certificate. The exact-range models deploy with explicit Bayesian beliefs.

The completed increments took 18 seconds (LP3), 12 minutes 7 seconds (LP13), 20 minutes 1 second (LD6) and 4 minutes 23 seconds (Mia) by the job timestamps. These are elapsed batch times while sharing the host. The machine-readable window data separately records accumulated playing fit time, exact strategic rounds and recorded traversal passes. The Phase A continuations do no additional teacher optimization. LP3 held the original 1,088-round teacher and stopped its strategic clock during replay. Mia's cumulative Adam count and independent best-response traces are in its log.

LD6 continues at 256/64 with factorized inputs to a controller cap of 256 fits after the 32-fit warm start. Mia continues at W64 to Adam step 32,768 and records independent evaluator snapshots every 512 steps, with its teacher and Adam schedule unchanged. LP13 follows Mia and continues 128/64 exact-range PV to 384 controller fits after the 64-fit warm start. Current tails still improve, including the slower LP13 tail. No representation conclusion follows from those unfinished fits. Native S0 remains independently gated on S8.
