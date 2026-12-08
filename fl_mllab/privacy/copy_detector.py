import io
import numpy as np
import torch

K_CAND, CHUNK = 64, 1000
GAUSS_SEED, GAUSS_STD = 146201, 1 / 255
AUDIT_SEED, AUDIT_N = 146203, 200
MAX_FPR, MIN_TPR = .01, .95


def to_flat(x):
    """uint8 HWC/CHW images or float [0,1] HWC -> float32 [N,3072] in HWC order (same order for every input)."""
    x = np.asarray(x)
    if x.ndim != 4: raise ValueError('4-D image batch required')
    if x.shape[1] == 3 and x.shape[-1] != 3: x = x.transpose(0, 2, 3, 1)
    if x.shape[1:] != (32, 32, 3): raise ValueError('32x32x3 images required')
    f = x.astype(np.float32) / 255. if x.dtype == np.uint8 else x.astype(np.float32)
    if not np.isfinite(f).all() or f.min() < 0 or f.max() > 1: raise ValueError('pixels must be finite in [0,1]')
    return torch.from_numpy(np.ascontiguousarray(f.reshape(len(f), -1)))


class Reference:
    def __init__(self, images_u8, group_ids, device=None):
        self.dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.R = to_flat(images_u8).to(self.dev); self.Rd = self.R.double(); self.rn = (self.R ** 2).sum(1)
        self.g = torch.as_tensor(np.asarray(group_ids, dtype=np.int64)).to(self.dev)
        if len(self.g) != len(self.R) or len(torch.unique(self.g)) < 2: raise ValueError('at least two reference groups required')

    @torch.no_grad()
    def top2(self, Q):
        """Q float32 [N,3072] (cpu). Returns dict of numpy arrays: d1,d2,g1,g2,i1,i2 (grouped) and r1,r2 (ungrouped records)."""
        out = {k: [] for k in ('d1', 'd2', 'g1', 'g2', 'i1', 'i2', 'r1', 'r2')}
        k = min(K_CAND, len(self.R))
        for s in range(0, len(Q), CHUNK):
            q = Q[s:s + CHUNK].to(self.dev); d2 = (q ** 2).sum(1)[:, None] + self.rn[None, :] - 2 * q @ self.R.T
            cand = d2.topk(k, dim=1, largest=False).indices
            ex = torch.linalg.vector_norm(q.double()[:, None, :] - self.Rd[cand], dim=2)
            o = ex.argsort(1); ex = ex.gather(1, o); cand = cand.gather(1, o); gc = self.g[cand]
            first_other = (gc != gc[:, :1]).float().argmax(1)
            if (gc[torch.arange(len(gc), device=gc.device), first_other] == gc[:, 0]).any(): raise RuntimeError('fewer than two groups among candidates; raise K_CAND')
            ar = torch.arange(len(q), device=q.device)
            out['d1'].append(ex[:, 0]); out['g1'].append(gc[:, 0]); out['i1'].append(cand[:, 0])
            out['d2'].append(ex[ar, first_other]); out['g2'].append(gc[ar, first_other]); out['i2'].append(cand[ar, first_other])
            out['r1'].append(ex[:, 0]); out['r2'].append(ex[:, 1])
        res = {k: torch.cat(v).cpu().numpy() for k, v in out.items()}
        if (res['d2'] <= 0).any(): raise ValueError('zero distance to two different groups: unresolved duplicate map (INFO)')
        return res

    @torch.no_grad()
    def brute_top2(self, Q):
        """Full float64 group-wise minimum, for the audit subset only."""
        q = Q.to(self.dev).double(); step = max(1, 200_000 // len(self.Rd))  # direct differences, never the expansion formula
        D = torch.cat([torch.linalg.vector_norm(q[i:i + step, None, :] - self.Rd[None], dim=2) for i in range(0, len(q), step)])
        labels, inv = torch.unique(self.g, return_inverse=True)
        mins = torch.full((len(q), len(labels)), float('inf'), dtype=D.dtype, device=D.device).scatter_reduce(1, inv[None].expand(len(q), -1), D, reduce='amin')
        v, ix = mins.sort(1)
        return v[:, 0].cpu().numpy(), v[:, 1].cpu().numpy(), labels[ix[:, 0]].cpu().numpy(), labels[ix[:, 1]].cpu().numpy()


def flags(res): return res['d1'] < res['d2'] / 3


def gu_flags(res): return res['r1'] < res['r2'] / 3


def audit(ref, Q, seed=AUDIT_SEED, n=AUDIT_N):
    idx = np.sort(np.random.default_rng(seed).choice(len(Q), min(n, len(Q)), replace=False)); sub = Q[idx]
    fast = ref.top2(sub); b1, b2, bg1, bg2 = ref.brute_top2(sub)
    ok = bool(np.allclose(fast['d1'], b1, rtol=0, atol=1e-9) and np.allclose(fast['d2'], b2, rtol=0, atol=1e-9) and (fast['g1'] == bg1).all())
    return dict(n=int(len(idx)), match=ok, max_abs_d1=float(np.abs(fast['d1'] - b1).max()), max_abs_d2=float(np.abs(fast['d2'] - b2).max()))


def jpeg95(x_u8):
    from PIL import Image
    out = []
    for im in x_u8:
        buf = io.BytesIO(); Image.fromarray(im).save(buf, format='JPEG', quality=95); buf.seek(0); out.append(np.asarray(Image.open(buf).convert('RGB')))
    return np.stack(out)


def shift1(x_u8):
    """Horizontal shift right by one pixel; the new first column is the reflect-padded column."""
    return np.pad(x_u8, ((0, 0), (0, 0), (1, 0), (0, 0)), mode='reflect')[:, :, :32, :]

