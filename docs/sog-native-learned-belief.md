# Learned beliefs in native SoG

This experiment uses the frozen #79 SoG–PDCFR+ search harness and the #82 native learned provider. The PUCT rule, seed stream, optimizer, chance compatibility, strategic realization reaches, exact support masks and opponent CFV handoff retain their original semantics. Evaluations use the exact complete-game scorer. #78 is the separate frozen exhaustive-network negative control.

## Training and inference contexts

The belief head starts from the original Gaussian initialization. It is the only fitted parameter group. The shared trunk and value/policy heads at 0, 128 and 512 episodes come from the corresponding #76 checkpoints. The head and its Adam state carry across stages. At each stage the head uses the archived policy and continuation-query replay from actual SoG actors of that training seed. The objective averages the two private-factor KL losses over supported seat targets. An all-zero factor supplies no target for that seat. There are four Adam fits per elapsed episode, batch size 64 and learning rate .001. The other seed's replay supplies a held-out check. This staged replay fit isolates the belief replacement from strategic retraining. A is the matched original exact-belief training and inference control.

| Context | Root NNUE inputs | Internal NNUE inputs |
| --- | --- | --- |
| A | Exact | Exact |
| B | Learned | Propagated from that local root's learned factors |
| C | Exact | Learned afresh at each queried public observation |
| D | Learned | Learned afresh at each queried public observation |

For B, a second pair of per-type factors starts at the real public decision at the local root. Each downstream own action multiplies the corresponding factor by the policy probability for that private type. Chance enters when reconstructing the compatible joint posterior. This auxiliary input stream has no write access to the exact strategic reach or gadget entry state. C and D substitute predicted NNUE inputs only. When there is zero search every decision is a root query, giving A = C and B = D. The approximate inputs can change backed-up values, expansions selected by the unchanged rule, and the resulting CFV caps. The exact-input reference's empirical safety behavior does not carry over automatically.

## Final checkpoint screen

| Context | Mixture, seed 0 | Mixture, seed 42 | Individual resolver scores, seed 0 | Individual resolver scores, seed 42 | Median seconds, seeds 0 / 42 |
| --- | ---: | ---: | --- | --- | --- |
| A | 0.494 | 0.428 | 0.803 / 0.500 | 0.922 / 0.499 | 3.64 / 3.67 |
| B | 0.943 | 0.728 | 1.146 / 0.767 | 1.096 / 0.813 | 3.75 / 3.79 |
| C | 11.965 | 6.272 | 5.333 / 21.798 | 12.081 / 5.623 | 3.81 / 3.68 |
| D | 8.071 | 12.203 | 8.550 / 9.593 | 12.239 / 13.984 | 3.83 / 4.00 |
| Materialized CVPN | 0.824 | 1.073 | 1.397 / 0.566 | 0.498 / 1.919 | 3.14 / 3.25 |

Scores are mBB/hand at 1,000 simulations after 512 episodes. A reproduces the exact reference. B preserves the main test-time scaling trend and reaches sub-mBB resolver mixtures. Replacing the internal inputs is much worse. Held-out mean joint TV after the final fit was .327 on training seed 0 and .318 on seed 42, versus .384 and .389 before the final-stage fit.

A–D used about 346–356 MiB peak process RSS in those cells, versus 450–452 MiB for materialized CVPN. C and D did not reduce RSS relative to A. B added 4,656 bytes of explicitly tracked neural factor scratch. For Leduc the original exact 96-observation factor table is 4,608 bytes. All arms retain exact strategic propagation, so these changes do not demonstrate memory scaling with larger private-type sets. The process peaks include Python, PyTorch, setup, warm-up and scoring, and exclude other contexts because each has a separate worker. The deployment clock excludes warm-up and exact scoring. Work counts and individual elapsed times are in the raw rows.

## Observations 50 and 53

The audit replays both resolver seeds at 300 and 1,000 simulations and asserts bitwise identity with the screened policy. It independently constructs exact two-seat best responses by sequence dynamic programming, checking the resulting payoffs against the established exact scorer. The report stores realized public reach under those responses, posterior TV, log ratios of factors where both inputs have support, and separate exact and model zero-support flags. The root comparison reports both deployed-profile and recorded local-resolve input factors. The internal-input control evaluates the learned head at the same public history. For B it replays the deployed parent-to-child likelihood from the learned parent factors. It describes that controlled propagation, with no claim about every iterative frontier query.

The diagnostic re-evaluates the complete policy after replacing the selected hero's rows under the observation with A's rows, including a variant that keeps the observation's own action fixed. This measures the best-response gain attributable to the specified substitution. For deterrence, it compares the actual handed-off cap with the opponent's exact local best response against the deployed hero continuation. Both use the same compatible roots and exact hero entry reach. Each private-type margin divides the cap minus the best-response CFV by that type's chance-weighted hero reach when positive.

B has a persistent deficit on obs 53 for training seed 42, resolver seed 0, hero 0, opponent type 0. Its conditional margin is −0.107 BB at 300 simulations and −1.586 BB at 1,000, versus +0.000012 and −0.141 for A. The branch's best-response reach under B is 3.91e-5 and 2.47e-6. A's corresponding reach at 1,000 is 1.94e-12. The whole-subtree substitution gains for B are +0.025 and −0.002 mBB/hand at the two budgets. The local deterrence deficit persists, while the particular graft does not explain the global loss at 1,000. LD6 remains gated on a configuration without a persistent off-path failure.

Within a fixed trained checkpoint, varying the search context, budget and resolver seed produced pairs of reachable posteriors at exactly the same observation. At obs 50 the maximum pairwise TV is .963 and .999 for training seeds 0 and 42. At obs 53 it is above .9999998 for both. By the triangle inequality any single posterior prediction from public history alone has TV of at least half the pairwise separation on one of those two observed contexts. These are worst-case statements for the recorded reachable pairs. They complement the average held-out TV and KL numbers.

[Raw best-response diagnostics](../results/sog-native-learned-belief/diagnostics/observations.jsonl) · [Identifiability witnesses](../results/sog-native-learned-belief/diagnostics/identifiability.json)

## Reproduction and archive

The complete evaluation has 150 cells across five treatments, two training seeds, three checkpoints and five simulation budgets. Each cell stores the individual exact deployed-policy results of resolver seeds 0 and 42, exact realization-mixture exploitability, timing, work and peak process RSS.

```sh
export PYTHONPATH="$PWD/build-cpp:$PWD/training"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v test_sog_learned_provider test_sog_native_deploy.NativeDeploymentParity.test_complete_reach_cap_allocation_policy_and_work
out=/tmp/sog-belief
python training/sog_belief_replay.py --output "$out/heads"
taskset -c 0 python training/evaluate_sog_belief.py --heads "$out/heads" --stages 512 --output "$out/screen"
taskset -c 0 python training/evaluate_sog_belief.py --heads "$out/heads" --stages 0 128 --output "$out/grid"
taskset -c 0 python training/diagnose_sog_belief.py --heads "$out/heads" --screen "$out/screen" --output "$out/diagnostics"
python training/report_sog_belief.py "$out"
```

[Full grid](../results/sog-native-learned-belief/grid.csv) · [Fitted head checkpoints and training traces](../results/sog-native-learned-belief/heads/) · [Final screen and full policies](../results/sog-native-learned-belief/screen/) · [Earlier checkpoints](../results/sog-native-learned-belief/grid/)
