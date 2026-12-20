"""Activation checkpointing that is also correct on Apple GPUs.

torch.utils.checkpoint replays the dropout state of the CPU and of CUDA devices when it recomputes a block in
backward, but not that of MPS: the recomputed dropout masks differ and the gradients are silently wrong.
"""
import torch
from torch.utils.checkpoint import checkpoint


def replay_checkpoint(fn, *args):
    """Run fn(*args) without storing its activations; backward recomputes it with the same dropout masks.

    At least one argument must be a tensor on the device fn runs on: it tells which random state to replay.
    """
    if not any(isinstance(a, torch.Tensor) and a.device.type == "mps" for a in args):
        return checkpoint(fn, *args, use_reentrant=False)

    state = None

    def run(*inputs):
        nonlocal state
        if state is None:                                  # forward pass: remember the state
            state = torch.mps.get_rng_state()
            return fn(*inputs)
        current = torch.mps.get_rng_state()                # backward pass: replay it, then put the current one back
        torch.mps.set_rng_state(state)
        try:
            return fn(*inputs)
        finally:
            torch.mps.set_rng_state(current)

    return checkpoint(run, *args, use_reentrant=False)
