"""CPU population-regression Flow Matching example, not an image benchmark."""
import numpy as np


def moments(mu, variance, t):
    """X=(1-t)Z+tY, U=Y-Z; affine velocity v(X)=aX+b."""
    if variance <= 0 or not 0 <= t <= 1:
        raise ValueError('positive variance and t in [0,1] required')
    ex = t * mu
    ex2 = (1-t)**2 + t*t*(variance+mu*mu)
    exu = t*(variance+mu*mu) - (1-t)
    return np.array([[ex2, ex], [ex, 1.]]), np.array([exu, mu])


def demo(seed=0, steps=240):
    """Exact full-batch gradients; equal client weights and local exposure."""
    if steps < 5 or steps % 5:
        raise ValueError('steps must be positive and divisible by 5')
    rng = np.random.default_rng(seed)
    initial = rng.normal(0, .1, 2)
    local = [moments(-1., .5, .5), moments(1., 1.5, .5)]
    h = np.mean([a for a, _ in local], axis=0)
    b = np.mean([a for _, a in local], axis=0)
    optimum = np.linalg.solve(h, b)
    lr = .2 / max(np.linalg.eigvalsh(a).max() for a, _ in local)

    def train(clients, e):
        w = initial.copy()
        for _ in range(steps // e):
            ends = []
            for hi, bi in clients:
                z = w.copy()
                for _ in range(e):
                    z -= lr*(hi @ z-bi)
                ends.append(z)
            w = np.mean(ends, axis=0)
        return w

    central = train([(h,b)], 1)
    out = {}
    for name, clients, e in [('central', [(h,b)],1), ('iid_e5',[(h,b)]*2,5),
                             ('skew_e1',local,1), ('skew_e5',local,5)]:
        w = train(clients,e)
        d = w-optimum
        out[name] = {'parameters': w.tolist(), 'excess_loss': float(d@h@d),
                     'distance_to_central': float(np.linalg.norm(w-central)), 'rounds': steps//e}
    return {'seed':seed, 'steps_per_client':steps, 't':.5, 'learning_rate':float(lr), 'results':out}
