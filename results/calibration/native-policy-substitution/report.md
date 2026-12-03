# Kuhn native substitution and exact deployment acceptance

The four Phase E checkpoints, #108 Python driver c8163f2 and native core
78c19ed match the prior policy-improvement experiment. No search budget
was raised. Root mode uses its existing 64 invocations of 256 rounds.
The resolve budget remains 256 local iterations and check interval 16.
Independent Python best responses agree with the native values per seat
within 1e-12 native units. The reported deviation gain for each seat
subtracts the actual profile value. Aggregate exploitability is half
the sum of the two gains.

## Prefix and continuation matrix

Values are absolute mBB/hand, each pair in seed 0/42 order. Every matrix
cell also records signed change from frozen, complete typed best-response
values, on-policy values and masses at each boundary, prefix and
continuation TV, actual seat/type entry ranges, independent path-product
checks and root action incentives.

| Prefix and continuation | KP3 | KP13 |
|---|---:|---:|
| Frozen and frozen | 0.02394 / 0.03150 | 0.03772 / 0.02085 |
| Searched and frozen | 6.810 / 6.794 | 0.461 / 0.407 |
| Frozen and fresh resolve, neural proposal and local check | 0.02394 / 0.03150 | 0.03772 / 0.02085 |
| Searched and accumulated | 0.567 / 0.566 | 0.502 / 0.462 |
| Searched and fresh resolve | 83.768 / 83.767 | 42.107 / 42.062 |
| Frozen and fresh finite exact-payoff solve, neural proposal bypassed | 55.560 / 55.563 | 13.261 / 34.143 |
| d1 with exact fixed frozen continuation values | 111.904 / 111.941 | 27.281 / 27.396 |
| d1 with finite exact-payoff nested optimization | 84.235 / 84.235 | 42.515 / 42.515 |
| Full depth, 128 rounds | 0.0000253 / 0.0000253 | 0.0000149 / 0.0000149 |

The direct neural candidate is retained at both frozen-prefix frontier
states. Both frozen-prefix replacements then reproduce the frozen
deployment exactly. Bypassing the neural candidate and minimizing the
exact-payoff conditional game from cold state produces a different and
globally vulnerable continuation even at the frozen entry ranges.

At the searched prefix, the first fresh replacement (obs 1) improves KP3's
prefix-only profile by about 6.35 mBB and changes KP13 by at most 0.0021.
The second (obs 2) adds 83.319/83.321 mBB in KP3 and 41.643/41.655 in
KP13. Its local gaps are about 1.13e-7 and 1.25e-7 native, respectively.
The largest loss is to seat 0. On KP3 the lowest type's opening action-1
counterfactual advantage changes from about 1.9e-5 native in the frozen
profile to 0.166667 in fresh resolve. Several private ranks are nearly
absent from searched boundary entry. For example, KP3 seat 0's middle
rank reaches obs 2 with probability about 4.95e-17 rather than the
frozen 1.07e-4/1.12e-4. The KP13 searched minimum is about 5.22e-19.
A global best response can change the entry decision, so the exact
conditional solve provides no deterrence guarantee there.

The raw fixture independently composes the two frontier replacements and
asserts rowwise equality with the driver's complete deployment. It uses
separate absolute entry ranges for every matrix cell. This reproduces the
failure with exact payoffs and with the established stitching semantics.
The evidence points to prefix/continuation incompatibility and off-path
incentives. Finite iterations can affect policy selection, while a
near-zero local gap by itself cannot support global acceptance.

## Transactional deployment policy

The diagnostic controller holds the frozen deployment as the initial
incumbent. Each proposal replaces a prefix, a continuation region or both,
and is scored by exact full-game best response before any pointer swap.
Numerical acceptance allows an increase of at most 1e-12 native. The native
optimizer used to generate proposals remains speculative and separate. The
test commits deployment only. There is no tested optimizer-state transplant
or claim that acceptance preserves optimizer convergence.

The same prefix, continuation and joint full-depth proposal form an exact
coordination-barrier fixture on KP3. In seed 0 the frozen reference is
0.02394 mBB. A full-depth prefix alone reaches 11.350 mBB and full-depth
continuations alone reach 22.671 mBB. The joint reaches 0.0000253 mBB.
Seed 42 has the same pattern. The exact oracle rejects both isolated
moves and accepts the joint. On KP13 it can accept the full-depth prefix
first, then the continuations. Every d1 changing proposal in the tested
queue is worse. Local gap alone would accept obs 2 and the joint fresh
resolve on all four seeds. Both are unsafe relative to the incumbent.

The raw native d1 root work is 90.41–90.44M history visits on KP3 and
660.29–670.72M on KP13, each at 98,304 neural state evaluations. Exact full
depth reaches its useful control point with 14,080 and 359,680 history
visits, respectively. Proposal work is listed once by generating arm and
shared between its accepted and rejected reuse. The trace separately records
entry calculation, exact local checks, local solves, updated regret rows,
cumulative and invocation times and exact global verification. The paired
resolve window and observed budget maxima remain in the previous matched
comparison. No driver implements a hard deadline. No matched-host or
allocator experiments were added to #112.

## Reproduction

Use the previous native policy-improvement build and controller workspace.

```bash
PYTHONPATH=training:CORE_BUILD:EXT_BUILD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python training/audit_native_policy_substitution.py RUNS MATRIX S8_TRAINING REPORT \
  --game kuhn
```

Repeat with `--game kuhn13`. The `--certificates` switch adds the independent
reference checks to the same candidate sequence.

## Certificate comparison

The candidate stream has 36 audited proposals and six strict global
improvements. Existing conditional-gap checks would admit eight unsafe
proposals and globally reject none of the six strict improvements. An
exact fixed-entry typed cap compares the two rivals' mass-weighted
per-private-type continuation best-response values and applies only when
the prefix is unchanged. The check credits the candidate-side local data
already calculated and charges a reference-side check for each changed
region. It is conservative for one-sided or two-sided replacements with
fixed prefix and disjoint continuations. A prefix change invalidates this
certificate. The harness rechecks every applicable candidate against the
oracle and finds no unsafe acceptances. It declines all six strict
improvements, including those outside its fixed-prefix domain.

A materialized C5 S_str baseline computes an additive span×TV bonus in
each rival's exact response recurrence. It uses reference own realization
reach and a conservative full terminal payoff span, and adds the two
one-seat bounds with the benchmark factor of one half. It upper-bounds
all observed deltas, admits only identity proposals, and declines all six
strict improvements. On KP3 the jointly improved candidate has an upper
bound around +453 mBB despite a measured decrease of 0.024–0.031 mBB.
The proof bound is a valid screen and too loose to support useful updates
in this queue.

The selective exact control reuses the unchanged opponent best-response
value when all changed rows belong to one seat. The affected best
response is recomputed exactly using the independent Python oracle.
It applies to three attempts per seed and matches the full oracle in each.
The Python reference does not demonstrate a native throughput advantage.
Its cost and the cached value provenance are itemized in the trace.

With search-side work already produced, rechecking local proposals in
this diagnostic adds 2,007/51,957 history visits per seed for KP3/KP13.
The typed caps add 192/4,992 further visits. The nine native complete
best-response calls take 40–53 microseconds on KP3 and 175–262
microseconds on KP13 in this run. The new Python checks run on an
otherwise shared host. They establish correctness and work attribution
rather than relative wall-clock throughput. For larger games or reused
envelopes, certificate construction and invalidation require a
separate matched-cost comparison.

An independently enumerated KP3 S_pd reference checks all 64 possible
rival pure plans for each affected seat. It upper-bounds all observed
proposal deltas and admits the strict coordinated improvement on both
seeds. The certified upper bounds for those joint moves are −0.0020
and −0.0084 mBB. The reference takes 126–145 ms per nine-candidate
queue on this host. KP13 exceeds the pure-plan enumeration cap, so a
scalable validated implementation remains a separate dependency.
