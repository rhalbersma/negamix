# SoG-trained exact-belief W64 NNUE in Leduc

[The frozen exhaustive-training checkpoint](https://github.com/rhalbersma/negamix/pull/75) supplied a strong direct policy and systematically worse search policies. This experiment trains the same three-head W64 architecture on SoG's search-enhanced self-play distribution. The frozen weights and their controls are preserved separately.

Two independent random starts use seeds 0 and 42 and the existing small Gaussian initialization. The actor is the procedural SoG predictive DCFR+ solver from #70/#72/#74 with its existing growing public tree. The actor uses 100 simulations per local resolve, the original exploration mixture for sampled self-play actions, and the per-iterate opponent CFV handoff. Chance enumeration within solves is exact. The same RNG stream draws PUCT samples and one reservoir-sampled non-root frontier query for the acting player's resolve. The original episode loop supplies policy targets. The existing finite 128-round simultaneous-RM+ continuation teacher supplies conditional-value targets on that reservoir-query distribution.

NNUE receives both exact range factors and reconstructs the joint belief with the known Leduc chance compatibility. Exact factors bypass the learned belief head throughout. The blind experiment keeps SoG's supervised Huber value loss in big-blind units and the 0.1 policy cross-entropy coefficient. The belief head remains in the network and does not receive a new auxiliary objective in this exact-override comparison. Nothing in the loss depends on an equilibrium checkpoint. Adam uses the SoG learning rate of 0.001, batches of 64 from both replay buffers, and four fits per episode. The architecture, phase ordering, continuation teacher, buffer capacities and sampling rules stay fixed across the two seeds.

The differential uses the same frozen CVPN on both the established materialized actor and the new procedural actor bridge. It checks the sampled observation, sampled factors, policy, traversal work, and per-iterate caps through two consecutive solves for each hero. This checks the training-query RNG consumption as well as deployment arithmetic. Native controller optimization is tracked independently and is outside this training comparison.

## Reproduction

Build the module as in the [native frontier guide](sog-native-procedural.md). Set the one-thread environment and run:

```sh
export PYTHONPATH="$PWD/build-cpp:$PWD/training"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v test_sog_nnue_training
for seed in 0 42; do
  python training/run_sog_nnue.py train --seed "$seed" --stages 0 128 512 \
    --output "/tmp/sog-trained/seed-$seed"
  python training/run_sog_nnue.py evaluate \
    --weights "/tmp/sog-trained/seed-$seed/"nnue-{0,128,512}.pt.gz \
    --simulations 0 33 100 300 1000 --eval-seeds 0 42 \
    --output "/tmp/sog-trained/grid-$seed.jsonl"
done
python training/report_sog_nnue_training.py /tmp/sog-trained
```

Checkpoints include the weights, Adam state, replay buffers, episode counter, RNG and work counters. Pass the existing checkpoint to `train --resume` and specify subsequent episodes with `--stages` to continue an interrupted run. Evaluation scores both seats with exact best responses to the complete continually resolving agent. Each row archives individual resolver scores, the exact seed mixture, mean of individual scores, construction time and strategic work. The mixture averages realization plans. It does not average behavioral rows directly. CPU contention in the grid affects elapsed measurements. The paired fixed-wall measurements live in #75 and the controller PR.
