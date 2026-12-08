"""Reproducible IID, label-Dirichlet and within-class feature partitions.

No image loading, learned feature extractor, or scientific config is changed.
Caller supplies immutable sample-order labels and (for FS) frozen MAE features.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _array_sha(x):
    x = np.ascontiguousarray(x)
    return hashlib.sha256(str(x.dtype).encode()+repr(x.shape).encode()+x.tobytes()).hexdigest()


def _kmeans(x, k, rng, max_iter=100):
    """Deterministic seeded k-means++ / Lloyd, float64 Euclidean distance.

    Empty clusters are repaired by moving the farthest eligible point from a
    non-singleton cluster. Identical features cannot identify meaningful groups;
    the deterministic tie repair still partitions sample IDs, flagged below.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all() or len(x) < k:
        raise ValueError("FS requires finite NxD features and at least K points per class")
    centers = [x[rng.randint(len(x))].copy()]
    for _ in range(1, k):
        d2 = np.min(np.sum((x[:, None]-np.asarray(centers)[None])**2, axis=2), axis=1)
        idx = rng.choice(len(x), p=d2/d2.sum()) if d2.sum() else rng.randint(len(x))
        centers.append(x[idx].copy())
    centers = np.asarray(centers)
    old = None
    for iteration in range(max_iter):
        d2 = np.sum((x[:, None]-centers[None])**2, axis=2)
        assign = np.argmin(d2, axis=1)
        counts = np.bincount(assign, minlength=k)
        for empty in np.flatnonzero(counts == 0):
            eligible = counts[assign] > 1
            distance = d2[np.arange(len(x)), assign]
            index = int(np.argmax(np.where(eligible, distance, -np.inf)))
            counts[assign[index]] -= 1
            assign[index] = empty
            counts[empty] += 1
        centers = np.asarray([x[assign == j].mean(0) for j in range(k)])
        if old is not None and np.array_equal(old, assign):
            break
        old = assign.copy()
    return assign, centers, dict(iterations=iteration+1,
                                inertia=float(np.sum((x-centers[assign])**2)),
                                distinct_feature_rows=int(len(np.unique(x, axis=0))),
                                max_iter_reached=bool(iteration+1 == max_iter))


def make_partition(labels, clients, mode="IID", seed=42, features=None, alpha=0.3, max_iter=100):
    """Return a JSON-ready manifest including every client index and histogram.

    FS client j receives cluster j independently within each class. Cluster IDs
    are class-local: there is no assertion that group j denotes the same semantic
    feature direction in different classes. No minimum-size rejection resampling
    is used for Dirichlet; empty clients are represented, never silently deleted.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels) or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError("labels must be a nonempty vector of nonnegative integers")
    labels = labels.astype(np.int64)
    if int(clients) != clients or clients <= 0:
        raise ValueError("clients must be a positive integer")
    clients = int(clients)
    rng = np.random.RandomState(seed)
    name = mode.upper()
    if name in {"IID-K", "IID"}:
        name = "IID"
    elif name in {"DIRICHLET", "LS", "LS-K"}:
        name = "Dirichlet"
    elif name in {"FS-K", "FS"}:
        name = "FS"
    else:
        raise ValueError("mode must be IID, Dirichlet or FS")
    class_count = int(labels.max())+1
    assignment = np.full(len(labels), -1, dtype=np.int64)
    groups, centers, diagnostics = {}, {}, {}
    if name == "IID":
        for k, indices in enumerate(np.array_split(rng.permutation(len(labels)), clients)):
            assignment[indices] = k
    else:
        if name == "Dirichlet" and (not np.isfinite(alpha) or alpha <= 0):
            raise ValueError("alpha must be positive")
        if name == "FS":
            features = np.asarray(features, dtype=np.float64)
            if features.ndim != 2 or len(features) != len(labels) or not np.isfinite(features).all():
                raise ValueError("FS requires aligned finite NxD features")
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            if name == "Dirichlet":
                rng.shuffle(indices)
                counts = rng.multinomial(len(indices), rng.dirichlet(np.full(clients, alpha)))
                for k, chunk in enumerate(np.split(indices, np.cumsum(counts)[:-1])):
                    assignment[chunk] = k
            else:
                local, center, diag = _kmeans(features[indices], clients, rng, max_iter)
                assignment[indices] = local
                groups[str(int(label))] = (np.bincount(local, minlength=clients)/len(local)).tolist()
                centers[str(int(label))] = center.tolist()
                diagnostics[str(int(label))] = diag
    records = []
    for k in range(clients):
        indices = np.flatnonzero(assignment == k)
        records.append(dict(client_id=k, indices=indices.tolist(), n=int(len(indices)),
                            label_histogram=np.bincount(labels[indices], minlength=class_count).tolist()))
    manifest = dict(schema="drifting-fl-partition-v1", mode=name, seed=int(seed), clients=records,
                    n=int(len(labels)), num_classes=class_count,
                    label_sha256=_array_sha(labels), assignment_sha256=_array_sha(assignment),
                    global_label_histogram=np.bincount(labels, minlength=class_count).tolist(),
                    empty_clients=[r["client_id"] for r in records if not r["n"]],
                    alpha=float(alpha) if name == "Dirichlet" else None,
                    feature_sha256=_array_sha(features) if name == "FS" else None,
                    class_group_proportions=groups, class_group_centers=centers,
                    class_group_diagnostics=diagnostics,
                    sample_group_ids=assignment.tolist() if name == "FS" else None,
                    note="FS group IDs are class-local; groups are compared with real proportions, never uniform")
    validate_manifest(manifest, labels)
    return manifest


def validate_manifest(manifest, labels):
    labels = np.asarray(labels, dtype=np.int64)
    if manifest["n"] != len(labels) or manifest["num_classes"] != int(labels.max())+1:
        raise ValueError("manifest dimensions mismatch")
    client_ids = [c["client_id"] for c in manifest["clients"]]
    if sorted(client_ids) != list(range(len(client_ids))):
        raise ValueError("client IDs must be contiguous and unique")
    flattened = [i for c in manifest["clients"] for i in c["indices"]]
    if sorted(flattened) != list(range(len(labels))):
        raise ValueError("partition does not cover every index exactly once")
    if manifest["label_sha256"] != _array_sha(labels):
        raise ValueError("label provenance mismatch")
    assignment = np.full(len(labels),-1,dtype=np.int64)
    for client in manifest["clients"]:
        idx = client["indices"]
        assignment[idx] = client["client_id"]
        expected = np.bincount(labels[idx], minlength=manifest["num_classes"]).tolist()
        if expected != client["label_histogram"] or len(idx) != client["n"]:
            raise ValueError("client histogram mismatch")
    if manifest["assignment_sha256"] != _array_sha(assignment):
        raise ValueError("assignment provenance mismatch")
    return True


def write_manifest(path, manifest):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n", encoding="utf-8")
