# Exhaustive CFR topology and policy regression

This PR covers Q1 and Q3-A/B on standard fixed-limit Leduc. Every chance outcome is enumerated. The five smaller benchmarks remain regression cases. Q1 and Q3 share the existing perfect-recall materialized game adapter. Q2 parity uses the independent procedural rules from the implicit backend. The working neural models in PRs #56 and #57 remain regression references.

## Q1 materialized tabular CFR

The adapter builds the graph once. Contiguous arrays store child edge slots, acting seats, information-set indices, absolute chance reach, terminal payoffs and the own-sequence mapping. Each seat update sweeps reaches forward and continuations backward in topological order, with the behavior held fixed through both sweeps. The code then applies the shared CFR recurrence. Alternation repeats those passes after the first seat updates. This uses the forward/backward organization described in §5.2 of the FSICFR tutorial while preserving perfect recall and the original histories. [Neller and Lanctot, An Introduction to Counterfactual Regret Minimization](https://cs.gettysburg.edu/~tneller/modelai/2013/cfr/cfr.pdf#page=24)

Start uniformly over legal actions with zero cumulative regret and realization-average mass. Report first crossings of each strict threshold by the deployed realization average. Every round has an exact global two-seat best-response evaluation. The evaluator performs one forward reach sweep and two terminal coefficient scans, including the initial uniform evaluation. The four strategic history passes per round are counted separately from the evaluator. Both types also scan the information-set arrays. The wall time includes graph construction and JIT, and the post-warmup column includes the strategic loop, evaluation and prior snapshot writes.

| Deployed threshold | CFR+ rounds | CFR+ strategic passes | CFR+ wall / warm seconds | Predictive rounds | Predictive strategic passes | Predictive wall / warm seconds |
|---|---:|---:|---:|---:|---:|---:|
| 100 mBB | 19 | 76 | 5.895 / 0.001 | 15 | 60 | 6.075 / 0.001 |
| 10 mBB | 79 | 316 | 5.901 / 0.007 | 90 | 360 | 6.082 / 0.008 |
| 1 mBB | 322 | 1,288 | 5.917 / 0.023 | 399 | 1,596 | 6.103 / 0.029 |
| 100 µBB | 1,113 | 4,452 | 5.968 / 0.074 | 1,588 | 6,352 | 6.179 / 0.105 |
| 10 µBB | 4,174 | 16,696 | 6.166 / 0.272 | 7,386 | 29,544 | 6.552 / 0.478 |
| 1 µBB | 26,557 | 106,228 | 7.753 / 1.859 | 10,837 | 43,348 | 6.808 / 0.734 |

The Leduc graph contains 1,936 histories, 1,935 edges and 288 information sets. The contiguous topology and public-feature arrays occupied 322,432 bytes combined, and the four strategic arrays occupied 27,648 bytes. Peak process RSS at all crossings was about 418 MiB including Python, Torch imports and JIT. Each threshold checkpoint includes the current policy, cumulative regrets, raw realization-average numerator, last innovation, deployed policy and common information-set coordinates. Its iteration is the next resume clock.

### Procedural equivalence

Use the same strategy recurrence with two exhaustive depth-first passes per round. Each procedural pass propagates reaches on descent and backs up values on return. Chance edge probabilities are recovered from the same absolute-reach ratio as the materialized version. Reverse visitation of siblings aligns the order of information-set CFV additions, and local child contributions are reduced in action-slot order. Own realization reach follows the unique perfect-recall own sequence.

The legacy visitor's arithmetic order is an archived negative control. At round 256, CFR+ current policy could differ by 0.0283 and predictive DCFR+ by 3.19e-6 from the materialized trajectory. Aligning addition order and conditional chance division gave bitwise agreement in current policy, cumulative regret, the average numerator and innovation in both schemes through the measured checkpoints at rounds 1, 2, 17, 64 and 256. The independent procedural and materialized best-response seat values agreed within floating-point tolerance.

## Q3-A/B policy-only learning

Each neural forward evaluates all public observations together and returns rows indexed by the acting private type. The W64 model uses FP64, Gaussian initialization and Adam. Its only head predicts policy scores, normalized over legal actions for evaluation. All trainable inputs describe public history. The exact teacher owns the tabular optimizer state and advances independently. Student inference, gradients and best responses never update that teacher.

Q3-A fits each saved realization-average checkpoint independently from the same Gaussian start for each seed. Q3-B visits those checkpoints in first-crossing order and carries forward the previous student weights. Both reset Adam moments at the start of each new target, isolating the effect of warm weights. All skill levels use the same fitting budget and the same exact teacher readout. A student fit uses no game-tree traversal in its Adam gradient. At each logged evaluation its own policy undergoes a separate exhaustive best response.

The 4,096-step joint-weights pilot reached 156.49 µBB against the 0.998 µBB CFR+ teacher. The retained recipe adds an Adam refinement with the dense trunk and shared tokens held fixed. Only existing public-history-specific sparse rows are updated in that refinement, so much of the remaining fit can proceed independently per public observation. The pilot reached 1.26 µBB after 8,192 total steps. Each main fit uses up to 4,096 full-network steps and 4,096 sparse-row steps. Both use cosine decay. Their initial learning rates are 0.001 and 0.0003. The common early stopping check requires maximum row TV at most 1e-4 and an exploitability gap within the larger of 1 µBB or 1% of the teacher value. Retain all terminal mismatches as results. The study ends before neural policy feedback enters the recurrence.

## Reproduction

Run from the repository root in the PR #56 training environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
out=/tmp/negamix-quadrants
for method in cfr+ pdcfr+; do
  python training/four_quadrant_cfr.py tabular --method "$method" \
    --iterations 262144 --output "$out/q1/$method"
  python training/four_quadrant_cfr.py parity --method "$method" \
    --iterations 256 --output "$out/parity/leduc/$method"
done
for stage in stationary sequential; do
  for method in cfr+ pdcfr+; do
    for seed in 0 42; do
      python training/materialized_policy.py "$stage" --method "$method" \
        --teacher "$out/q1/$method" --seed "$seed" --steps 4096 --polish-steps 4096 \
        --output "$out/q3/$stage/$method/$seed"
    done
  done
done
python -m unittest -q test_four_quadrant test_cfr_optimizer test_gradient_selfplay
```

Q2's native rules and PR #57's policy distillation were checked for overlap. This benchmark uses a continuing uniform exact teacher and public-only full-tree supervised fits, separate from Claude's warm-started search distillation. [PR #56](https://github.com/rhalbersma/negamix/pull/56) · [PR #57](https://github.com/rhalbersma/negamix/pull/57)
