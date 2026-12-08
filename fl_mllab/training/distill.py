"""Portable one-step student distillation from a trained compact FM teacher.

The teacher is the shared model, not a collection of client models. This
auxiliary server-side stage uses Gaussian noise and no real training images.
"""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
import numpy as np
from .image_models import Velocity,fm_sample


class OneStepStudent(nn.Module):
    def __init__(self,conditional=False,width=64):
        super().__init__()
        self.velocity=Velocity(conditional,width)
    def forward(self,z,y=None):
        return z+self.velocity(z,torch.zeros(len(z),device=z.device),y)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--updates",type=int,default=1000)
    p.add_argument("--teacher-steps",type=int,default=32)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    a=p.parse_args()
    if min(a.updates,a.teacher_steps,a.batch)<1 or a.lr<=0: p.error("positive training quantities required")
    ck=torch.load(a.teacher,map_location="cpu",weights_only=True)
    if ck["config"]["model"]!="fm": p.error("expected portable FM teacher checkpoint")
    conditional=bool(ck["config"]["conditional"])
    torch.manual_seed(a.seed)
    teacher=Velocity(conditional).to(a.device).eval().requires_grad_(False)
    teacher.load_state_dict(ck["model"])
    student=OneStepStudent(conditional).to(a.device)
    opt=torch.optim.Adam(student.parameters(),lr=a.lr)
    a.out.mkdir(parents=True,exist_ok=False)
    history=[]
    for i in range(a.updates):
        z=torch.randn(a.batch,3,32,32,device=a.device)
        y=torch.randint(10,(len(z),),device=a.device) if conditional else None
        target=fm_sample(teacher,z,steps=a.teacher_steps,y=y)
        opt.zero_grad(set_to_none=True)
        loss=(student(z,y)-target).square().mean()
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite distillation loss")
        loss.backward(); opt.step()
        history.append({"unit":i+1,"loss":float(loss.detach())})
    with torch.no_grad():
        z=torch.randn(16,3,32,32,device=a.device)
        y=torch.arange(16,device=a.device)%10 if conditional else None
        fake=student(z,y).clamp(-1,1)
    torch.save({"model":student.state_dict(),"conditional":conditional,"teacher_steps":a.teacher_steps},a.out/"student.pt")
    np.save(a.out/"samples.npy",fake.cpu().numpy())
    if y is not None: np.save(a.out/"conditioning_labels.npy",y.cpu().numpy())
    (a.out/"history.json").write_text(json.dumps(history,indent=2))

if __name__=="__main__":main()
