"""Registers ``calibrated_yielding`` in the training process, then runs Halo's stock environmental GRPO script.

torchrun --nproc_per_node=N calibrated_yielding/scripts/train_grpo.py <config.yaml> [--key=value ...]
"""

import cy.register  # noqa: F401
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

with_distributed_teardown(main)()
