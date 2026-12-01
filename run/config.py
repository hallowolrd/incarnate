"""Global experiment configuration.

Set DEVICE via environment variable (or edit DEVICE below) to switch all
runners between CPU and GPU without touching any RQS block.

Usage:
    python -m run.run_hfg_parallel --rq RQ1        # auto-detect
    DEVICE=cuda:0 python -m run.run_hfg_parallel --rq RQ1
    python -m run.run_hfg_parallel --rq RQ1 --device cpu     # CLI override
"""
from __future__ import annotations

import os


def _resolve_device() -> str:
    """Resolve 'auto' / env var to a concrete torch device string.

    Default is 'cpu': for the arm env's 256x256 MLP + NumPy rollout, CPU
    parallel (4 workers) is ~3x faster than CUDA serial on this box.
    Set DEVICE=cuda:0 to opt back into GPU.
    """
    raw = os.environ.get("DEVICE", "cpu")
    if raw != "auto":
        return raw
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# Default device. 'auto' detects CUDA; override with DEVICE=... or CLI --device.
DEVICE: str = _resolve_device()

# Default training budget (steps). All RQS blocks inherit unless overridden.
TOTAL_STEPS: int = int(os.environ.get("TOTAL_STEPS", "60000"))

# Eval seed (fixed, paired across all agents/stacks).
EVAL_SEED: int = 12345

# Eval episodes for final evaluation.
EVAL_EPISODES: int = 10

# Eval interval for learning curve (every N steps).
EVAL_INTERVAL: int = 10000
