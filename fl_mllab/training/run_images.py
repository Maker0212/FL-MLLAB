"""Train portable CIFAR-10 FM/Drifting baselines; synthetic smoke mode available."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .federated import FederatedTrainer
from .image_models import Velocity,Generator,fm_loss,fm_sample
from .drifting import drift_loss
from ..partitions import make_partition


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["fm","drifting"],required=True)
    p.add_argument("--method",choices=["fedavg","fedsgd","fedadam","fedprox"],default="fedavg")
    p.add_argument("--partition",choices=["IID","Dirichlet","FS"],default="IID")
    p.add_argument("--clients",type=int,default=4)
    p.add_argument("--rounds",type=int,default=10)
    p.add_argument("--local-steps",type=int,default=1)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--server-lr",type=float,default=1e-3)
    p.add_argument("--prox-mu",type=float,default=0.)
    p.add_argument("--clip",type=float,default=0.)
    p.add_argument("--local-optimizer",choices=["sgd","adam"],default="sgd")
    p.add_argument("--alpha",type=float,default=.3)
    p.add_argument("--conditional",action="store_true")
    p.add_argument("--sample-count",type=int,default=16)
    p.add_argument("--sample-batch",type=int,default=32)
    p.add_argument("--sample-seed",type=int,default=1000)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--download",action="store_true")
    p.add_argument("--synthetic",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if min(a.clients,a.rounds,a.batch,a.local_steps,a.sample_count,a.sample_batch)<1 or (a.conditional and a.model!="fm"): p.error("invalid training configuration")
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    if a.synthetic:
        labels=np.repeat(np.arange(10),32)
        images=rng.integers(0,256,size=(len(labels),32,32,3),dtype=np.uint8)
    else:
        from torchvision.datasets import CIFAR10
        ds=CIFAR10(str(a.data),train=True,download=a.download)
        images,labels=ds.data,np.asarray(ds.targets)
    features=images.reshape(len(labels),8,4,8,4,3).mean((2,4)).reshape(len(labels),-1) if a.partition=="FS" else None
    manifest=make_partition(labels,a.clients,a.partition,seed=a.seed,features=features,alpha=a.alpha)
    groups=[np.asarray(x["indices"]) for x in manifest["clients"]]
    if any(len(g)==0 for g in groups): raise ValueError("empty client; choose another seed/alpha")
    weights=[len(g)/len(labels) for g in groups]
    model=(Velocity(a.conditional) if a.model=="fm" else Generator()).to(a.device)
    trainer=FederatedTrainer(model,weights,a.method,a.local_steps,a.lr,a.server_lr,a.prox_mu,a.clip,a.local_optimizer)
    a.out.mkdir(parents=True,exist_ok=False)
    def loss_fn(m,cid,step):
        ids=rng.choice(groups[cid],a.batch,replace=len(groups[cid])<a.batch)
        x=torch.from_numpy(images[ids]).permute(0,3,1,2).to(a.device,dtype=torch.float32)/127.5-1
        y=torch.as_tensor(labels[ids],device=a.device,dtype=torch.long) if a.conditional else None
        return fm_loss(m,x,y) if a.model=="fm" else drift_loss(m(torch.randn(len(x),m.zdim,device=a.device)),x)
    history=[]
    for r in range(a.rounds):
        history.append({"round":r+1,"loss":trainer.round(loss_fn),"examples":(r+1)*a.clients*a.local_steps*a.batch})
    model.eval()
    sample_rng=torch.Generator(device=a.device).manual_seed(a.sample_seed)
    generated=[]
    with torch.no_grad():
        for start in range(0,a.sample_count,a.sample_batch):
            count=min(a.sample_batch,a.sample_count-start)
            if a.model=="fm":
                y=torch.arange(start,start+count,device=a.device)%10 if a.conditional else None
                batch=fm_sample(model,torch.randn(count,3,32,32,device=a.device,generator=sample_rng),steps=16,y=y)
            else:
                batch=model(torch.randn(count,model.zdim,device=a.device,generator=sample_rng))
            generated.append(batch.cpu())
    samples=torch.cat(generated)
    y=torch.arange(a.sample_count)%10 if a.conditional else None
    torch.save({"model":model.state_dict(),"config":{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}},a.out/"model.pt")
    np.save(a.out/"samples.npy",samples.cpu().numpy())
    if a.model=="fm" and a.conditional: np.save(a.out/"conditioning_labels.npy",y.cpu().numpy())
    (a.out/"history.json").write_text(json.dumps(history,indent=2))
    (a.out/"partition.json").write_text(json.dumps(manifest,indent=2))
    (a.out/"config.json").write_text(json.dumps(vars(a),default=str,indent=2))

if __name__=="__main__": main()
