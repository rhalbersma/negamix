# Native learned-belief provider

This separate branch adds the learned-belief input as an opt-in provider for the frozen #79 search harness. It matches the existing PyTorch NNUE inference with `ranges=None`. The two learned rank distributions are masked to the ranks allowed by the public chance model, and the same compatibility-weighted joint posterior enters the strategic trunk. The belief head uses the cached public latent.

The existing exact realization reaches still drive the game backup, own-reach and chance accounting, and opponent CFV handoff. The exact factors also retain their existing use for the zero-opponent-range leaf mask. The provider toggle only changes the factors seen by the value and policy network. The original C++ local training resolver retains the exact-belief path.

The verification uses the archived #76 weights to exercise both providers. At all 96 public observations, the learned native value and policy outputs agree with PyTorch within 2e-13, including queries supplied with zero exact factors. Changing the supplied factors leaves the learned network outputs bitwise identical. Both modes deploy legal policies, and the exact mode retains its complete parity with the hybrid. The belief head from #76 was bypassed in the original SoG training, so this interface test supplies no quality claim for a trained belief model.

```sh
PYTHONPATH="$PWD/build-cpp:$PWD/training" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -m unittest -v test_sog_learned_provider test_sog_native_deploy
```
