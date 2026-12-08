"""Fixed synthetic feature comparison; not a training/FID experiment."""
import numpy as np
from .numpy_reference import drift_reference


def demo(seed=0):
    rng=np.random.default_rng(seed)
    gen=rng.normal(size=(1,16,4)).astype(np.float32)
    clients=[rng.normal(-1,1,(1,32,4)).astype(np.float32),
             rng.normal(1,1,(1,32,4)).astype(np.float32)]

    def displacement(pos):
        _,stats=drift_reference(gen,pos)
        return stats['goal_scaled']*stats['scale_inputs']-gen.astype(np.float64)

    pooled=displacement(np.concatenate(clients,axis=1))
    local=np.mean([displacement(x) for x in clients],axis=0)
    n=np.linalg.norm(pooled)
    return {'relative_displacement_error':float(np.linalg.norm(local-pooled)/n) if n else None,
            'cosine':float(np.vdot(local,pooled)/(np.linalg.norm(local)*n)) if n and np.linalg.norm(local) else None,
            'seed':seed,'positive_samples_per_client':32,'generated_queries':16}
