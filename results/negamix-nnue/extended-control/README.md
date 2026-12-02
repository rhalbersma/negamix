# Extended five-output network: archived control runs

These are runs of the transitional extended network (`training/bvp_closed_loop.py`, stage `control`). The network has global policy, local policy, belief, scalar value and CFV heads. In this stage every auxiliary weight is zero, so the network trains exactly like the policy-only persistent-Adam reference of #63. The test `test_bvp_closed_loop` verifies the run is bitwise identical to that reference.

The archived traces also record the accuracy of the untrained auxiliary heads, and their potential gradient interference on the shared trunk.

The broad 96-run grid of the extended network was stopped when the priority moved to the three-headed NegamixNNUE. MP's control runs were incomplete at the time and are not archived.
