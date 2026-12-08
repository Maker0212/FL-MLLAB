"""Checkpoint-independent LoRA factor aggregation diagnostic."""
import numpy as np


def compare_factors(a,b,weights=None):
    """A: (K,r,in), B: (K,out,r). Shared rank and scale; no base weight needed."""
    a,b = np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if (a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or
            a.shape[1] != b.shape[2] or min(*a.shape,*b.shape) <= 0 or
            not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('finite compatible nonempty A and B arrays required')
    k = len(a)
    p = np.ones(k)/k if weights is None else np.asarray(weights,dtype=np.float64)
    if p.shape != (k,) or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1):
        raise ValueError('weights must be nonnegative and sum to one')
    p = p/p.sum()
    abar,bbar = np.einsum('k,kri->ri',p,a),np.einsum('k,kor->or',p,b)
    exact = np.einsum('k,koi->oi',p,b@a)
    factor = bbar@abar
    residual = factor-exact
    covariance = -np.einsum('k,koi->oi',p,(b-bbar)@(a-abar))
    spread = np.sqrt(np.dot(p,np.sum((b@a-exact)**2,axis=(1,2))))
    err, denom = np.linalg.norm(residual),np.linalg.norm(exact)
    return {'absolute_error':float(err), 'relative_to_exact':float(err/denom) if denom else None,
            'relative_to_client_spread':float(err/spread) if spread else None,
            'identity_max_abs_error':float(np.max(np.abs(residual-covariance)))}


def demo(seed=0):
    rng=np.random.default_rng(seed)
    a=rng.normal(size=(4,3,8)); b=rng.normal(size=(4,6,3))
    return compare_factors(a,b)
