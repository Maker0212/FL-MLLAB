"""Compact image models for portable FL baselines (not historical UNet/DriftXpress)."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Velocity(nn.Module):
    def __init__(self,conditional=False,width=64):
        super().__init__()
        self.conditional=conditional
        self.net=nn.Sequential(nn.Conv2d(4+(10 if conditional else 0),width,3,padding=1),
            nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),
            nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,3,3,padding=1))
    def forward(self,x,t,y=None):
        t=t.reshape(-1,1,1,1).expand(-1,1,*x.shape[-2:])
        inp=[x,t]
        if self.conditional:
            if y is None: raise ValueError("class labels required")
            inp.append(F.one_hot(y,10).to(x.dtype)[:,:,None,None].expand(-1,-1,*x.shape[-2:]))
        return self.net(torch.cat(inp,dim=1))


class Generator(nn.Module):
    def __init__(self,zdim=64,width=64):
        super().__init__()
        self.zdim=zdim
        self.net=nn.Sequential(nn.Linear(zdim,width*4*4*4),nn.Unflatten(1,(width*4,4,4)),
            nn.ConvTranspose2d(width*4,width*2,4,2,1),nn.GroupNorm(8,width*2),nn.SiLU(),
            nn.ConvTranspose2d(width*2,width,4,2,1),nn.GroupNorm(8,width),nn.SiLU(),
            nn.ConvTranspose2d(width,3,4,2,1),nn.Tanh())
    def forward(self,z): return self.net(z)


def fm_loss(model,x,y=None):
    z=torch.randn_like(x)
    t=torch.rand(len(x),device=x.device)
    tt=t[:,None,None,None]
    return (model((1-tt)*z+tt*x,t,y)-(x-z)).square().mean()


@torch.no_grad()
def fm_sample(model,z,steps=32,y=None):
    if steps<1: raise ValueError("positive steps required")
    x=z
    for i in range(steps):
        t=torch.full((len(x),),i/steps,device=x.device)
        x=x+model(x,t,y)/steps
    return x.clamp(-1,1)
