"""Run the original FM UNet training component with an explicit local data root."""
import argparse
from dataclasses import asdict
from pathlib import Path
import torch
from torchvision.datasets import CIFAR10
from .fm_original import Plan, PLANS, build
from .io import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",choices=list(PLANS),default="B2-FA-IID")
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--upstream",type=Path,help="local torchcfm source checkout; required for official central loop")
    p.add_argument("--download",action="store_true")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--units",type=int,help="override training units for a smoke run")
    p.add_argument("--batch",type=int)
    p.add_argument("--local",type=int,help="override local steps")
    p.add_argument("--checkpoint-every",type=int)
    p.add_argument("--resume",type=Path)
    a=p.parse_args()
    cfg=asdict(PLANS[a.plan])
    cfg["seed"]=a.seed
    for k in ("units","batch","local","checkpoint_every"):
        if getattr(a,k) is not None: cfg[k]=getattr(a,k)
    if min(cfg["units"],cfg["batch"],cfg["local"],cfg["checkpoint_every"])<1: p.error("positive training quantities required")
    if cfg["policy"]=="central" and a.upstream is None: p.error("central requires --upstream")
    plan=Plan(**cfg)
    a.out.mkdir(parents=True,exist_ok=False)
    ds=CIFAR10(str(a.data),train=True,download=a.download)
    trainer=build(plan,ds,torch.device(a.device),a.upstream)
    contract={"plan":cfg,"entry":"portable-original-fm","device":a.device}
    if a.resume: trainer.resume(a.resume,contract)
    rows=[]
    while trainer.unit<plan.units:
        loss=trainer.advance()
        rows.append({"unit":trainer.unit,"loss":loss})
        if trainer.unit%max(1,plan.checkpoint_every)==0 or trainer.unit==plan.units:
            trainer.checkpoint(a.out/f"checkpoint_{trainer.unit}.pt",contract)
    write_json(a.out/"training.json",{"config":contract,"history":rows})

if __name__=="__main__": main()
