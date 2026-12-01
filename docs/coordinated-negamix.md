# Coordinated directions under opponent entry commitments

License: Boost Software License 1.0.

## Why the original ray missed

Replay the identical 161 frozen Kuhn and standard Leduc probe cases from PR #32. Of 158 strict LP opportunities, the original finite ray found 51. Every one of the other 107 had a positive right derivative at a binding opponent entry cap. Convexity rules out any positive movement along such a ray in exact arithmetic. A finer line search on the same direction cannot fix that failure. The regression fixture has two private decision rows whose isolated moves each violate a different entry constraint. Their coordinated move attains the unrestricted local optimum.

## Proposed directions and certificate

Let `x` be the incumbent absolute realization plan and `D` contain a small basis of flow-preserving displacements. The columns come from the CFR candidate, individual legal-row alternatives, and a linear realization-flow oracle against one observed opponent response. Retrieve the latter by walking the resolving player's sequence parents backwards. It can activate actions where a single row move would have zero mass. Select up to the configured rank after ranking by sparse opponent payoff sensitivity and removing dependent columns. This enumerates single-row proposals, with no enumeration of their combinations.

An active opponent continuation supplies one linear lower support for each counterfactual entry value. The projected proposal removes components that violate that support's active halfspaces and nonnegative realization directions at the incumbent. It uses Dykstra projection and a positivity-limited line. The selected supporting responses only approximate the full tangent cone when there are ties.

The small restricted LP optimizes `x + D alpha`. It keeps all affected realization masses nonnegative, couples the entry constraints through the same coordinates, and minimizes the summed entry epigraph. It separates violated epigraphs using the exact opponent response map. Distinct best replies supply new cuts. The stabilized experiment bounds the normalized coordinates to [−4, 4] and clips negative roundoff in the support slack of the relaxed master. Deployment recomputes every exact entry value following reconstruction of legal behavior. It falls back to the existing vector ray or incumbent. The ordinary nested deployment certificate still verifies any chosen candidate. The unrestricted local LP is called only by diagnostics.

## Results

| Method | Captured / 158 | Median fraction of local LP improvement | Pooled fraction of improvement |
|---|---:|---:|---:|
| Original finite ray | 51 | — | — |
| Projected directions | 137 | 0.23% | 8.29% |
| Restricted LP, four columns | 119 | 99.78% | 62.92% |
| Stabilized restricted LP, four columns | 128 | 99.87% | 70.40% |
| Stabilized restricted LP, eight columns | 108 | 75.00% | 70.39% |
| Stabilized restricted LP, twelve columns | 102 | 69.14% | 70.39% |

Pooled fraction is the sum of certified gains divided by the sum of unrestricted LP gains. Median fraction includes failures as zeros. The four-column unbounded master reported 26 numerical or apparent unbounded statuses, compared with six non-success statuses after stabilization. Wider stabilized bases had fewer solver failures and still captured fewer certified opportunities under the tested cut budgets. This is measured performance of the proposal generator and finite certificate, with no claim that expanding an exactly optimized feasible span worsens its mathematical optimum.

Projection frequently finds a very small safe step. The four-column restricted solve achieves much larger progress when it succeeds. It took about **3.3 ms** median after shared map preparation, compared with about **0.5 ms** for projection. The unrestricted diagnostic took about **2.3 ms** including its own matrix setup, so the small LP has not established a latency advantage on these small scopes. The integration uses it only where a binding derivative rules out the original ray. Raw results preserve per-variant work and independent two-seat best responses.

![Opportunity capture and per-method time](../results/negamix-coordinated-directions/capture-and-cost.png)

## Reproduction

Unpack PR #29's frozen Kuhn and Leduc checkpoints next to the corresponding raw training JSON. Copy PR #32's `scout-probe.jsonl.gz` there as `pr32-probe.jsonl.gz`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python training/test_negamix_directions.py -v
python training/probe_negamix_directions.py --inputs inputs --output directions.jsonl.gz
python training/report_negamix_directions.py --input directions.jsonl.gz --output report
```

All solver work uses frozen checkpoints. The follow-up PR compares the complete pipeline, including cache construction and the unchanged certificate.
