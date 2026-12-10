"""Run the original FM UNet training component with an explicit local data root."""
import argparse
import hashlib
import subprocess
import numpy as np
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
    p.add_argument("--stop-after",type=int,help="stop at a unit within the full plan, without changing its contract")
    a=p.parse_args()
    cfg=asdict(PLANS[a.plan])
    cfg["seed"]=a.seed
    for k in ("units","batch","local","checkpoint_every"):
        if getattr(a,k) is not None: cfg[k]=getattr(a,k)
    if min(cfg["units"],cfg["batch"],cfg["local"],cfg["checkpoint_every"])<1: p.error("positive training quantities required")
    if cfg["policy"]=="central" and a.upstream is None: p.error("central requires --upstream")
    if cfg["policy"]!="fedavg" and cfg["local"]!=1: p.error("local steps only apply to FedAvg")
    if a.stop_after is not None and not 1<=a.stop_after<=cfg["units"]: p.error("stop-after outside plan")
    upstream_revision=None
    if cfg["policy"]=="central":
        upstream_revision=subprocess.check_output(["git","-C",str(a.upstream),"rev-parse","HEAD"],text=True).strip()
        dirty=subprocess.check_output(["git","-C",str(a.upstream),"status","--porcelain","--untracked-files=all"],text=True)
        if upstream_revision!="7c653857de4c25b979a740ef8b6a5d5ddb09b6c1" or dirty.strip(): p.error("central requires the clean pinned upstream checkout")
    plan=Plan(**cfg)
    a.out.mkdir(parents=True,exist_ok=False)
    ds=CIFAR10(str(a.data),train=True,download=a.download)
    trainer=build(plan,ds,torch.device(a.device),a.upstream)
    h=hashlib.sha256()
    for arr in (ds.data,np.asarray(ds.targets,dtype=np.int64)):
        arr=np.ascontiguousarray(arr)
        h.update(str(arr.shape).encode()); h.update(str(arr.dtype).encode()); h.update(memoryview(arr).cast("B"))
    contract={"plan":cfg,"entry":"portable-original-fm-v2","device":a.device,"dataset_sha256":h.hexdigest(),"upstream_revision":upstream_revision}
    if a.resume: trainer.resume(a.resume,contract)
    rows=[]
    limit=a.stop_after if a.stop_after is not None else plan.units
    if limit<=trainer.unit: p.error("stop-after must exceed resumed unit")
    while trainer.unit<limit:
        loss=trainer.advance()
        rows.append({"unit":trainer.unit,"loss":loss})
        if trainer.unit%max(1,plan.checkpoint_every)==0 or trainer.unit==limit:
            trainer.checkpoint(a.out/f"checkpoint_{trainer.unit}.pt",contract)
    write_json(a.out/"training.json",{"config":contract,"history":rows,"completed":trainer.unit==plan.units})

if __name__=="__main__": main()
