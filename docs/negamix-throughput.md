# Negamix search throughput and cache locality

This milestone profiles PR #36 at matching two-ply, four-iteration settings and compares two changes that require no persistent history adjacency.

1. For a nested visit, partition the parent forest’s exact compatible contexts into immediate public child scopes. Keep absolute chance and sequence identities with each context. Use the same path sort order as replay and explicitly check occurrence counts, including zero-reach contexts. Independent online root lookup still starts at the rules root, but filters incompatible successors before building strategic contexts. An observation-rank array supports public-prefix queries. It stores one rank per information set without storing subtree memberships.
2. While assembling a hierarchical continuation book, route cutoff contexts from the temporary prefix into the first version of each block. This avoids decoding the same frontier IDs from the root during construction. The temporary dictionary is released with the prefix. A changed continuation can reconstruct from the encoded frontier IDs. The sum tree and exact support certificate are unchanged.

A public forest partition is exact because each local child includes every compatible parent context that survives the chosen public action or revelation. The terminal coefficient factorization is unchanged. For each hero, multiply each leaf payoff by its absolute chance and its fixed hero suffix reach, then sum by opponent sequence and editable hero sequence. Reusing an existing cutoff context leaves these factors and sequence IDs invariant. Exact entry-cap checking still uses the unpruned response map.

## Profiling protocol

Use the PR #29 frozen final realization average for seeds 0 and 42, both optimizers, and the exact-Nash cases from the earlier ladder. Run two complete passes per case and sample three online hands for the seed 0 final averages. Charge setup separately in the raw rows. JIT is warmed. Profile a separate call with cProfile to avoid charging instrumentation to the wall-time comparisons. The exclusive-time buckets separate Python construction and dispatch. Native Numba and sparse work can appear at the call site or in the unattributed bucket. The attribution is a function-level decomposition, with allocation/accounting covering identified allocator and size-estimation calls rather than process-wide native allocation. All non-coordination methods match explicit deployed policy arrays exactly across the 68 paired cases. The raw controls preserve policy and timing differences when coordination changes the proposal.

| Leduc median, final averages | Pass (ms) | Edges per pass | Sampled hand (ms) |
| --- | ---: | ---: | ---: |
| Explicit | 104.5 | compiled | 7.08 |
| PR #36 streaming | 270.8 | 47,193 | 34.67 |
| Local-context streaming | 242.5 | 36,405 | 35.60 |
| PR #36 hierarchical blocks, 256 KiB | 427.9 | 106,797 | 57.10 |
| Local contexts and cutoff reuse, 256 KiB | 295.9 | 28,497 | 42.01 |

The profiled PR #36 streaming pass spent about 60 ms in rule successors, 55 ms in protocol/transition identities, 33 ms in compatible-context enumeration, and 34 ms in strategic indexing. The corresponding explicit costs for the first two are absent, while its context and indexing buckets were about 5 and 10 ms. Prefix reconstruction was about 14 ms implicit versus 15 ms explicit. Hashing was about 7 ms for both and certification wrappers about 16 versus 15 ms. The optimizer wrapper was about 10–12 ms. Streaming map generation accounted for about 46 ms versus 11 ms. The block path added about 79 ms of classified allocation and accounting. Roughly 180 ms on the implicit streaming path remained in other Python/native calls. The new traversal reduced measured compatible-context time from 33 ms to 4 ms and rule/identity time from 115 ms to 83 ms. In an isolated Leduc root-block build, using current cutoff contexts reduced edges from 9,657 to 5,565 and elapsed time from 27.0 to 19.9 ms. A separate exact scalar traversal using a reversible sequence cursor took 3.42 ms versus 5.01 ms for immutable context traversal. It still allocates rule state objects and does not change deployed search. Rule successor generation, context construction and replay have the clearest native-kernel candidates. Prefix optimization already calls compiled kernels.

## Cache locality

The diagnostic table traces key accesses outside the production memory accounting. A first observation or key family is compulsory. A first compatible family with an incompatible requested depth or seat is tagged key mismatch, a subset of full-key compulsory accesses. Previously admitted entries displaced by a capacity decision are capacity misses. Entries too large to admit, disabled retention and explicit clears are recorded separately. Version-invalidated response lookups carry a separate counter within structural hits. The raw phase-level leaf hits are lookup hits and do not imply fixed suffix version matches. The trace dictionaries are research instrumentation and are disabled on timed passes.

At 256 KiB the second complete Leduc pass experienced 485 capacity misses and no lookup hits. A repeated public boundary instead had five hits in the second call. At 8 MiB the second scan had 485 table lookup hits, including 194 response entries. Of these response entries 51 required version repair. Incremental reconstruction reused 80 blocks and updated 122. The depth change caused 388 depth/seat key mismatches while the public root records remained reusable. These are three distinct forms of reuse. The five original games exhibit repeated-search reuse and versioned continuation reuse here. Physical-state transposition reuse is measured separately in the scaling milestone.

## Projected coordination

The original ray rejection remains the trigger. Conditional on a blocked ray, try the existing cheap projected-direction generator first. If its certified gain falls below the requested threshold, run the restricted LP. In the complete final-average replay, restricted-only ran 1,802 LP solves and yielded 1.064 micro-BB/hand median at 657 ms. Accepting any certified projected improvement ran 722 LP solves and yielded 1.148 micro-BB/hand median at 484 ms. Requiring a projected gain of 1e-8 payoff units ran 1,459 LP solves and yielded 1.070 micro-BB/hand at 617 ms. These are threshold trade-offs on the frozen sample. All deployments retained exact certification and the incumbent fallback.

## Reproduce

Extract the checkpoint inputs as in the implicit-graph milestone.

~~~sh
mkdir -p throughput
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for game in pennies rps perturbed kuhn leduc; do
  python training/probe_negamix_throughput.py --game "$game" --inputs inputs \
    --output "throughput/$game.jsonl.gz"
done
python training/probe_negamix_scratch.py > throughput/scratch.txt
python training/report_negamix_scaling.py --experiment throughput --raw throughput \
  --output throughput-report
PYTHONPATH=training python -m unittest test_negamix_throughput test_negamix_transposition \
  test_negamix_implicit test_generic_negamix test_generic_neural_ladder \
  test_negamix_nested test_negamix_block_cache test_negamix_directions
~~~

There were 38 passing tests. The experimental modes still fall behind the explicit adapter in matched Leduc time. The online bypass of incompatible children reduces allocation, but nested parent-context reuse only helps when a parent search context actually exists.

