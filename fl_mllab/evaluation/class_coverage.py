"""Class proportions and per-class manifold recall from external predictions/features."""
import numpy as np
from .feature_metrics import precision_recall


def class_coverage(real_labels,fake_labels,real_features,fake_features,classes=10,k=3):
    r=np.asarray(real_labels); f=np.asarray(fake_labels)
    x=np.asarray(real_features); y=np.asarray(fake_features)
    if r.ndim!=1 or f.ndim!=1 or x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1] or not len(r) or not len(f) or len(r)!=len(x) or len(f)!=len(y):
        raise ValueError("invalid labels/features")
    if not np.issubdtype(r.dtype,np.integer) or not np.issubdtype(f.dtype,np.integer) or np.any((r<0)|(r>=classes)) or np.any((f<0)|(f>=classes)): raise ValueError("invalid class IDs")
    if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError("nonfinite features")
    pr=np.bincount(r,minlength=classes)/len(r)
    pf=np.bincount(f,minlength=classes)/len(f)
    rows=[]
    for c in range(classes):
        rc,fc=x[r==c],y[f==c]
        score=precision_recall(rc,fc,k)["recall"] if min(len(rc),len(fc))>k else None
        rows.append({"class":c,"real_proportion":float(pr[c]),"generated_proportion":float(pf[c]),
                     "real_count":len(rc),"generated_count":len(fc),"recall":score})
    return {"total_variation":float(np.abs(pr-pf).sum()/2),"classes":rows}
