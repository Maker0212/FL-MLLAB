"""Float64 feature-space metrics. Samples, not seed replicates, are the unit here."""
import numpy as np
from scipy import linalg
import torch


def moments(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or x.shape[1]<1 or not np.isfinite(x).all():
        raise ValueError('features need >=2 finite rows')
    return x.mean(0), np.atleast_2d(np.cov(x, rowvar=False))


def trace_sqrt_product(cov1, cov2):
    """tr sqrtm(cov1 @ cov2) for PSD inputs via two symmetric eigendecompositions.

    With S = cov1^(1/2), cov1 @ cov2 and S @ cov2 @ S (PSD) have the same eigenvalues
    (similar when cov1 is invertible; the singular case follows by continuity). Thus the principal
    square root has trace sum(sqrt(eig(S cov2 S))). Same quantity as scipy sqrtm for PSD covariances. The point is robustness: with n < d (480 images, d=1024/2048)
    cov1 @ cov2 is singular and sqrtm can return imaginary/non-finite parts; eigh of a PSD matrix cannot.
    """
    w, v = np.linalg.eigh(cov1)
    root1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = root1 @ cov2 @ root1
    lam = np.linalg.eigvalsh((m + m.T) / 2)
    scale = max(float(np.abs(lam).max()), 1e-300)
    return float(np.sqrt(np.clip(lam, 0, None)).sum()), {
        'method': 'eigh', 'min_eigenvalue': float(lam.min()), 'min_cov1_eigenvalue': float(w.min()),
        'relative_negative_mass': float(-lam[lam < 0].sum() / scale)}


def gaussian_fd(mu1, cov1, mu2, cov2, eps=1e-6, imag_tol=1e-3, method='eigh'):
    mu1, mu2, cov1, cov2 = [np.asarray(x, dtype=np.float64) for x in (mu1, mu2, cov1, cov2)]
    if mu1.ndim!=1 or not len(mu1) or mu1.shape != mu2.shape or cov1.shape != (len(mu1),len(mu1)) or cov1.shape != cov2.shape or not all(np.isfinite(x).all() for x in (mu1, mu2, cov1, cov2)):
        raise ValueError('invalid Gaussian moments')
    if method == 'eigh':
        tr_root, diag = trace_sqrt_product(cov1, cov2)
        result = float(np.sum((mu1 - mu2)**2) + np.trace(cov1) + np.trace(cov2) - 2 * tr_root)
        if result < -1e-5 * max(1., float(np.trace(cov1) + np.trace(cov2))):
            raise FloatingPointError(f'negative FD beyond roundoff: {result}')
        return max(0., result), dict(diag, regularized=False)
    if method!='sqrtm': raise ValueError('unknown FD method')
    root = linalg.sqrtm(cov1 @ cov2)
    regularized = False
    if not np.isfinite(root).all():
        offset = np.eye(cov1.shape[0]) * eps
        root = linalg.sqrtm((cov1 + offset) @ (cov2 + offset))
        regularized = True
    imag = float(np.max(np.abs(root.imag))) if np.iscomplexobj(root) else 0.
    diag_imag=float(np.max(np.abs(np.diag(root).imag))) if np.iscomplexobj(root) else 0.
    if diag_imag > imag_tol or not np.isfinite(root).all():
        raise FloatingPointError(f'FD matrix sqrt invalid: imaginary={imag}')
    result = float(np.sum((mu1 - mu2)**2) + np.trace(cov1) + np.trace(cov2) - 2 * np.trace(root.real))
    if result < -1e-5:
        raise FloatingPointError(f'negative FD beyond roundoff: {result}')
    return max(0., result), {'regularized': regularized, 'max_imaginary': imag,
                            'max_diagonal_imaginary':diag_imag,'eps': eps,'imag_tol':imag_tol}


def fd(x, y):
    return gaussian_fd(*moments(x), *moments(y))


def kid_unbiased(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1] or not x.shape[1] or min(len(x),len(y))<2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('KID needs aligned finite feature matrices with >=2 samples')
    d = x.shape[1]
    xx, yy, xy = (x @ x.T / d + 1)**3, (y @ y.T / d + 1)**3, (x @ y.T / d + 1)**3
    return float((xx.sum() - np.trace(xx)) / (len(x) * (len(x) - 1))
                 + (yy.sum() - np.trace(yy)) / (len(y) * (len(y) - 1)) - 2 * xy.mean())


def kid(x, y, subsets=20, subset_size=100, seed=0):
    x,y=np.asarray(x),np.asarray(y)
    if subsets<1 or subset_size > min(len(x), len(y)) or subset_size < 2:
        raise ValueError('KID subset too large/small')
    rng = np.random.default_rng(seed)
    values = [kid_unbiased(x[rng.choice(len(x), subset_size, False)], y[rng.choice(len(y), subset_size, False)])
              for _ in range(subsets)]
    return {'mean': float(np.mean(values)), 'sd': float(np.std(values, ddof=1)) if len(values) > 1 else 0.,
            'values': values, 'subset_size': subset_size}


def precision_recall(real, fake, k=3, chunk=256):
    real, fake = torch.as_tensor(real, dtype=torch.float64), torch.as_tensor(fake, dtype=torch.float64)
    if real.ndim!=2 or fake.ndim!=2 or real.shape[1]!=fake.shape[1] or real.shape[1]<1 or not torch.isfinite(real).all() or not torch.isfinite(fake).all() or min(len(real), len(fake)) <= k or k < 1 or chunk<1:
        raise ValueError('PR k outside sample size')
    def radii(x):
        return torch.cat([torch.cdist(x[i:i+chunk], x).kthvalue(k + 1, dim=1).values
                          for i in range(0, len(x), chunk)])
    rr, rf = radii(real), radii(fake)
    def inside(query, manifold, radius):
        return float(torch.cat([(torch.cdist(query[i:i+chunk], manifold) <= radius[None, :]).any(1)
                                for i in range(0, len(query), chunk)]).double().mean())
    return {'precision': inside(fake, real, rr), 'recall': inside(real, fake, rf), 'k': k}


def bootstrap_fd(fake, real, repeats=200, seed=0):
    rng = np.random.default_rng(seed)
    values = [fd(fake[rng.integers(len(fake), size=len(fake))],
                 real[rng.integers(len(real), size=len(real))])[0] for _ in range(repeats)]
    return {'sd': float(np.std(values, ddof=1)), 'values': values}


def logistic_fit(x, y, classes, l2, max_iter=100):
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.long)
    model = torch.nn.Linear(x.shape[1], classes, dtype=torch.float64)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    opt = torch.optim.LBFGS(model.parameters(), max_iter=max_iter, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y) + .5 * l2 * model.weight.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return model


def classifier_calibrate(train, y, dev, truth, classes, lambdas=(0., .001, .01), folds=3, seed=0):
    # Standardization computed on each train fold only, then on full train for final fit.
    rng = np.random.default_rng(seed)
    assignments = np.zeros(len(y), dtype=int)
    for c in range(classes):
        ids = np.flatnonzero(y == c)
        rng.shuffle(ids)
        assignments[ids] = np.arange(len(ids)) % folds
    scores = []
    for penalty in lambdas:
        fold_scores = []
        for fold in range(folds):
            a, b = train[assignments != fold], train[assignments == fold]
            mu, sd = a.mean(0), a.std(0).clip(1e-8)
            model = logistic_fit((a-mu)/sd, y[assignments != fold], classes, penalty)
            pred = model(torch.as_tensor((b-mu)/sd, dtype=torch.float64)).argmax(1).detach().numpy()
            fold_scores.append(float(np.mean(pred == y[assignments == fold])))
        scores.append(float(np.mean(fold_scores)))
    chosen = int(np.argmax(scores))
    mu, sd = train.mean(0), train.std(0).clip(1e-8)
    model = logistic_fit((train-mu)/sd, y, classes, lambdas[chosen])
    probs = model(torch.as_tensor((dev-mu)/sd, dtype=torch.float64)).softmax(1).detach().numpy()
    pred = probs.argmax(1)
    pred[probs.max(1) < .5] = classes
    confusion = np.zeros((classes, classes + 1), dtype=int)
    np.add.at(confusion, (truth, pred), 1)
    return {'accuracy': float(np.mean(pred == truth)), 'ambiguous_fraction': float(np.mean(pred == classes)),
            'confusion': confusion.tolist(), 'per_domain_accuracy': [float(confusion[c, c] / max(1, confusion[c].sum()))
                                                                    for c in range(classes)],
            'cv_scores': scores, 'lambdas': list(lambdas), 'selected_l2': lambdas[chosen], 'p_amb': .5}, {
            'weight': model.weight.detach(), 'bias': model.bias.detach(),
            'mean': torch.from_numpy(mu), 'std': torch.from_numpy(sd)}
