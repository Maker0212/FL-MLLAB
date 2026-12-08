"""Float64 transcription of drift_loss.py@45ff0330 (MIT; see THIRD_PARTY_LICENSE).

Independent NumPy arithmetic, including self-distance floor, affinity floor,
weighted scale, force centering, and separate RMS at each temperature.
Inputs are quantized to float32 exactly as upstream, then evaluated in float64.
"""
import numpy as np


def softmax(x, axis):
    a = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return a / np.sum(a, axis=axis, keepdims=True)


def drift_reference(gen, fixed_pos, fixed_neg=None, weight_gen=None,
                    weight_pos=None, weight_neg=None, R_list=(.2, .05, .02)):
    q = lambda x: np.asarray(x, dtype=np.float32).astype(np.float64)
    gen, pos = q(gen), q(fixed_pos)
    neg = np.zeros_like(gen[:, :0]) if fixed_neg is None else q(fixed_neg)
    wg = np.ones(gen.shape[:2]) if weight_gen is None else q(weight_gen)
    wp = np.ones(pos.shape[:2]) if weight_pos is None else q(weight_pos)
    wn = np.ones(neg.shape[:2]) if weight_neg is None else q(weight_neg)
    target = np.concatenate([gen, neg, pos], axis=1)
    w = np.concatenate([wg, wn, wp], axis=1)
    # Direct differences avoid cancellation of self dot products in float64.
    dist = np.sqrt(np.maximum(np.sum((gen[:, :, None] - target[:, None])**2, axis=-1), 1e-8))
    scale = (dist * w[:, None]).mean() / w.mean()
    scale_inputs = max(scale / np.sqrt(gen.shape[-1]), 1e-3)
    x, y = gen / scale_inputs, target / scale_inputs
    d = dist / max(scale, 1e-3)
    ng = gen.shape[1]
    d += np.pad(np.eye(ng), ((0, 0), (0, neg.shape[1] + pos.shape[1])))[None] * 100.
    fields, raw_rms = [], []
    for r in R_list:
        logits = -d / r
        affinity = np.sqrt(np.maximum(softmax(logits, -1) * softmax(logits, -2), 1e-6)) * w[:, None]
        an, ap = np.split(affinity, [ng + neg.shape[1]], axis=-1)
        coeff = np.concatenate([-an * ap.sum(-1, keepdims=True), ap * an.sum(-1, keepdims=True)], -1)
        force = np.einsum("biy,byx->bix", coeff, y) - coeff.sum(-1)[..., None] * x
        rms2 = (force**2).mean()
        raw_rms.append(rms2)
        fields.append(force / np.sqrt(max(rms2, 1e-8)))
    field_r = np.stack(fields)
    goal = x + field_r.sum(axis=0)
    loss = ((x - goal)**2).mean(axis=(-1, -2))
    return loss, {"goal_scaled": goal, "field_r": field_r, "scale": scale,
                  "scale_inputs": scale_inputs, "rms2": np.asarray(raw_rms)}
