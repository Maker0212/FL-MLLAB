"""CIFAR-10 FL classification with/without caller-provided generated images.

The augmented arm replaces part of each local batch, matching round/update and
sample exposure counts. It does not increase the number of training samples
processed. Generated labels are supplied, not independently validated.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ..partitions import make_partition
from ..training.federated import FederatedTrainer


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.GroupNorm(8,32),nn.ReLU(),
            nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.GroupNorm(8,64),nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1)),nn.Flatten(),nn.Linear(64,10))
    def forward(self,x):return self.net(x)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--download",action="store_true")
    p.add_argument("--generated",type=Path,required=True,help="NCHW [-1,1] float images")
    p.add_argument("--labels",type=Path,required=True,help="integer conditioning labels")
    p.add_argument("--fraction",type=float,default=.25)
    p.add_argument("--clients",type=int,default=4)
    p.add_argument("--rounds",type=int,default=20)
    p.add_argument("--local-steps",type=int,default=5)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--alpha",type=float,default=.3)
    p.add_argument("--lr",type=float,default=.01)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if min(a.clients,a.rounds,a.local_steps,a.batch)<1 or not 0<a.fraction<1 or a.lr<=0:p.error("invalid configuration")
    nfake=round(a.batch*a.fraction)
    if not 0<nfake<a.batch:p.error("fraction must give at least one real and fake item")
    fx=np.load(a.generated,allow_pickle=False);fy=np.load(a.labels,allow_pickle=False)
    if fx.ndim!=4 or fx.shape[1:]!=(3,32,32) or not len(fx) or fy.shape!=(len(fx),) or not np.issubdtype(fy.dtype,np.integer) or np.any((fy<0)|(fy>=10)) or not np.isfinite(fx).all() or np.any((fx< -1)|(fx>1)):p.error("invalid generated arrays")
    from torchvision.datasets import CIFAR10
    train=CIFAR10(str(a.data),train=True,download=a.download)
    test=CIFAR10(str(a.data),train=False,download=a.download)
    labels=np.asarray(train.targets)
    manifest=make_partition(labels,a.clients,"Dirichlet",seed=a.seed,alpha=a.alpha)
    groups=[np.asarray(c["indices"]) for c in manifest["clients"]]
    if any(not len(g) for g in groups):p.error("empty client")
    weights=[len(g)/len(labels) for g in groups]
    def real_batch(ds,ids):
        return torch.from_numpy(ds.data[ids]).permute(0,3,1,2).to(a.device,dtype=torch.float32)/127.5-1,torch.as_tensor(np.asarray(ds.targets)[ids],device=a.device,dtype=torch.long)
    a.out.mkdir(parents=True,exist_ok=False)
    results={}
    for name in ("real_only","augmented"):
        torch.manual_seed(a.seed)
        rng=np.random.default_rng(a.seed); fake_rng=np.random.default_rng(a.seed+1)
        model=Classifier().to(a.device)
        trainer=FederatedTrainer(model,weights,"fedavg",a.local_steps,a.lr)
        def loss_fn(m,c,s):
            # Draw the same real candidate count in both arms, then replace the tail.
            ids=rng.choice(groups[c],a.batch,replace=len(groups[c])<a.batch)
            x,y=real_batch(train,ids)
            if name=="augmented":
                j=fake_rng.integers(len(fx),size=nfake)
                x=torch.cat([x[:-nfake],torch.as_tensor(fx[j],device=a.device,dtype=torch.float32)])
                y=torch.cat([y[:-nfake],torch.as_tensor(fy[j],device=a.device,dtype=torch.long)])
            return nn.functional.cross_entropy(m(x),y)
        history=[{"round":r+1,"loss":trainer.round(loss_fn)} for r in range(a.rounds)]
        model.eval();correct=0
        with torch.no_grad():
            for i in range(0,len(test),128):
                x,y=real_batch(test,np.arange(i,min(i+128,len(test))))
                correct+=int((model(x).argmax(1)==y).sum())
        results[name]={"accuracy":correct/len(test),"examples":a.rounds*a.clients*a.local_steps*a.batch,"history":history}
        torch.save(model.state_dict(),a.out/f"{name}.pt")
    (a.out/"results.json").write_text(json.dumps(results,indent=2))
    (a.out/"config.json").write_text(json.dumps(vars(a),default=str,indent=2))
    (a.out/"partition.json").write_text(json.dumps(manifest,indent=2))

if __name__=="__main__":main()
