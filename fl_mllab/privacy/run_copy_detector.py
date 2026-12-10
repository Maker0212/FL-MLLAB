"""Grouped pixel-copy diagnostic on caller-provided arrays; not formal DP."""
import argparse
import json
import numpy as np
from .copy_detector import Reference,to_flat,flags,audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",required=True)
    p.add_argument("--groups",required=True)
    p.add_argument("--query",required=True)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    r,g,q=[np.load(x,allow_pickle=False) for x in (a.reference,a.groups,a.query)]
    ref=Reference(r,g,a.device)
    flat=to_flat(q)
    result=ref.top2(flat)
    check=audit(ref,flat)
    if not check["match"]: raise RuntimeError("candidate detector failed brute-force audit; no valid count reported")
    print(json.dumps({"queries":len(flat),"flagged":int(flags(result).sum()),"audit":check,
                      "note":"uncalibrated grouped pixel-copy diagnostic; no privacy guarantee"},indent=2))

if __name__=="__main__":main()
