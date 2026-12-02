# Procedural traversal of the same SoG public search tree

This change replaces Leduc's materialized private-history sweeps with on-demand successors for the frozen predictive DCFR+ controller. The search still uses the same public observations, the same PUCT and CFR-average mixture, the same per-simulation expansion and the same continual resolving gadget. Procedural traversal is the order in which the current search tree is backed up. Search allocation still decides which public state enters that tree.

The procedural chart retains public paths and stable information-set and sequence coordinates. It visits all compatible private histories under the active public tree. The first recursive pass obtains exact range factors and gathers the frontier. The second visits subtrees in reverse depth-first order so each information-set CFV accumulates in the same order as the materialized reverse pass. Each parent adds its action terms in forward slot order. Chance ratios use consecutive absolute chance reaches. Frontier evaluations use the same frozen neural decoder and zero-opponent-mass rule. Private history records exist only in the working prefix and the immediate public entry context. The game adapter still enumerates compatible histories during coordinate discovery.

Numba's seeded generator and the procedural legacy RandomState give the same draws for this frozen path. The differential checks the sequence of expanded observations, usable probabilities, exact reaches, final continuation values and per-iterate CFV cap terms on 24 local solves at both the root and a non-root gadget. It also checks complete two-seat deployment on seeds 0 and 42 at 0, 5, 17 and 33 simulations. Scores, work counters and policy arrays agree bitwise in these cases. No changes were made to PUCT, the optimizer or trained weights.

The materialized chart reports 410,872 bytes of array layout. The procedural chart holds zero persistent hidden-history topology bytes. Public coordinates, transient Python objects and strategic arrays still occupy memory. At 33 simulations, the complete procedural deployment takes about 15.0 to 20.7 seconds per seed in this audit, compared with about 0.185 seconds on the materialized backend. The two backends are pure Python and compiled array kernels respectively. This is a parity reference with a substantial throughput regression. Its work-matched strategy equals the materialized strategy on the measured cases, while the wall-clock results are a separate negative finding.

Run from the repository root with the archived optimizer checkpoints and standard scientific Python environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
python -m unittest -q test_sog_procedural
python training/benchmark_sog_procedural.py --output /tmp/sog-procedural-parity.jsonl
```

[Measured local solves and complete deployments](../results/sog-procedural-parity/trace.jsonl)
