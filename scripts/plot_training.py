"""Plot portable training history. Loss scales are not comparable across model families."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("history",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r=json.loads(a.history.read_text())
    if isinstance(r,dict): r=r["history"]
    if not r: p.error("empty history")
    key="round" if "round" in r[0] else "unit"
    fig,ax=plt.subplots(figsize=(6,3.6))
    ax.plot([x[key] for x in r],[x["loss"] for x in r],color="black",linewidth=1.3)
    ax.set(xlabel=key.capitalize(),ylabel="Training loss")
    ax.grid(alpha=.2)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.out,dpi=180)

if __name__=="__main__":main()
