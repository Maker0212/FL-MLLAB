"""Differentiable pooled-image feature Drifting baseline.

Uses the original reference operator for stopped targets. This is a portable
small model with fixed average-pooled RGB features, not DINO/MAE/DriftXpress.
"""
import numpy as np
import torch
from torch.nn import functional as F
from ..numpy_reference import drift_reference


def drift_loss(generated,positive,temperatures=(.2,.05,.02)):
    if generated.ndim!=4 or positive.ndim!=4:
        raise ValueError("NCHW images required")
    g=F.avg_pool2d(generated,4).flatten(1).unsqueeze(0)
    p=F.avg_pool2d(positive,4).flatten(1).unsqueeze(0)
    _,stats=drift_reference(g.detach().cpu().numpy(),p.detach().cpu().numpy(),R_list=temperatures)
    goal=torch.as_tensor(stats["goal_scaled"],device=g.device,dtype=g.dtype)
    scale=float(stats["scale_inputs"])
    return (g/scale-goal).square().mean()
