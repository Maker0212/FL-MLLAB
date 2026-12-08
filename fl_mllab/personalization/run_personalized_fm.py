"""Portable personalized image FM: shared outer blocks, optional private middle block.

Uses the original parameter partition interface. This is not the historical
CIFAR-100 site-adaptation experiment. No mutable normalization buffers.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ..partitions import make_partition
from ..training.image_models import fm_loss,fm_sample
from .private_block import split,merge,aggregate,selfcheck


class SiteVelocity(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.input=nn.Sequential(nn.Conv2d(4,width,3,padding=1),nn.GroupNorm(8,width),nn.SiLU())
        self.mid_block=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(8,width),nn.SiLU())
        self.output=nn.Conv2d(width,3,3,padding=1)
    def forward(self,x,t,y=None):
        time=t.reshape(-1,1,1,1).expand(-1,1,*x.shape[-2:])
        return self.output(self.mid_block(self.input(torch.cat([x,time],1))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["shared","private"],default="private")
    p.add_argument("--clients",type=int,default=4)
    p.add_argument("--rounds",type=int,default=10)
    p.add_argument("--local-steps",type=int,default=5)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--alpha",type=float,default=.3)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--download",action="store_true")
    p.add_argument("--synthetic",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if min(a.clients,a.rounds,a.local_steps,a.batch)<1 or a.lr<=0:p.error("invalid training configuration")
    torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    if a.synthetic:
        labels=np.repeat(np.arange(10),32)
        images=rng.integers(0,256,(len(labels),32,32,3),dtype=np.uint8)
    else:
        from torchvision.datasets import CIFAR10
        ds=CIFAR10(str(a.data),train=True,download=a.download)
        images,labels=ds.data,np.asarray(ds.targets)
    manifest=make_partition(labels,a.clients,"Dirichlet",seed=a.seed,alpha=a.alpha)
    groups=[np.asarray(c["indices"]) for c in manifest["clients"]]
    if any(not len(g) for g in groups):p.error("empty client")
    weights=[len(g)/len(labels) for g in groups]
    model=SiteVelocity().to(a.device)
    state=model.state_dict()
    selfcheck(state)
    shared,private=split(state)
    private_states=[{k:v.clone() for k,v in private.items()} for _ in groups]
    if a.mode=="shared": shared={**shared,**private}
    from ..training.federated import weighted_mean
    a.out.mkdir(parents=True,exist_ok=False)
    history=[]
    for r in range(a.rounds):
        uploads=[];losses=[]
        for c,ids in enumerate(groups):
            model.load_state_dict(merge(shared,private_states[c]) if a.mode=="private" else shared)
            opt=torch.optim.Adam(model.parameters(),lr=a.lr)
            client_losses=[]
            for _ in range(a.local_steps):
                batch=rng.choice(ids,a.batch,replace=len(ids)<a.batch)
                x=torch.from_numpy(images[batch]).permute(0,3,1,2).to(a.device,dtype=torch.float32)/127.5-1
                opt.zero_grad(set_to_none=True)
                loss=fm_loss(model,x)
                if not torch.isfinite(loss):raise FloatingPointError("nonfinite loss")
                loss.backward();opt.step()
                client_losses.append(float(loss.detach()))
            s,pv=split(model.state_dict())
            if a.mode=="private":
                uploads.append(s);private_states[c]=pv
            else: uploads.append({**s,**pv})
            losses.append(sum(client_losses)/len(client_losses))
        shared=aggregate(uploads,weights) if a.mode=="private" else weighted_mean(uploads,weights)
        history.append({"round":r+1,"loss":float(np.dot(weights,losses)),"client_losses":losses,
                        "uplink_bytes":sum(t.numel()*t.element_size() for t in shared.values())*len(groups)})
    torch.save(shared,a.out/"shared.pt")
    # Client-local artifacts are intentionally separate and not server uploads.
    for c in range(len(groups)):
        if a.mode=="private":torch.save(private_states[c],a.out/f"client_{c}_private.pt")
        model.load_state_dict(merge(shared,private_states[c]) if a.mode=="private" else shared)
        sample=fm_sample(model,torch.randn(16,3,32,32,device=a.device),steps=16)
        np.save(a.out/f"client_{c}_samples.npy",sample.cpu().numpy())
    (a.out/"history.json").write_text(json.dumps(history,indent=2))
    (a.out/"partition.json").write_text(json.dumps(manifest,indent=2))

if __name__=="__main__":main()
