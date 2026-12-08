"""Compute feature-space FD, KID and precision/recall from two NPY matrices."""
import argparse
import json
import numpy as np
from .feature_metrics import fd,kid,precision_recall


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--real",required=True); p.add_argument("--fake",required=True)
    p.add_argument("--subset-size",type=int,default=100)
    p.add_argument("--subsets",type=int,default=20)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--k",type=int,default=3)
    a=p.parse_args()
    x,y=[np.load(f,allow_pickle=False) for f in (a.real,a.fake)]
    if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1] or not np.isfinite(x).all() or not np.isfinite(y).all(): p.error("finite aligned feature matrices required")
    score,diag=fd(x,y)
    print(json.dumps({"feature_fd":score,"fd_diagnostics":diag,
                      "kid":kid(x,y,a.subsets,a.subset_size,a.seed),
                      "precision_recall":precision_recall(x,y,a.k)},indent=2,allow_nan=False))

if __name__=="__main__":main()
