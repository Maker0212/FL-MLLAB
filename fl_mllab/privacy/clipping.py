"""Per-example gradient clipping check; explicitly not a DP mechanism."""
import math
import torch


def clipped_mean(per_example,clip_norm):
    """Mapping of name -> [batch,*parameter_shape], global L2 norm per example."""
    if not per_example or not math.isfinite(clip_norm) or clip_norm<=0:
        raise ValueError("positive finite clip norm required")
    first=next(iter(per_example.values()))
    n=len(first)
    if not n or any(len(x)!=n or not torch.isfinite(x).all() for x in per_example.values()):
        raise ValueError("finite nonempty gradients with aligned batch axes required")
    norm=sum(x.reshape(n,-1).double().square().sum(1) for x in per_example.values()).sqrt()
    scale=(clip_norm/norm.clamp_min(1e-30)).clamp(max=1)
    result={k:(v*scale.to(v.dtype).reshape((n,)+(1,)*(v.ndim-1))).mean(0) for k,v in per_example.items()}
    return result,{"clipped_fraction":float((norm>clip_norm).double().mean()),
                   "max_raw_norm":float(norm.max()),"max_clipped_norm":float((norm*scale).max())}
