"""Full-participation serial FL simulation with explicit client and server optimizers.

No secure aggregation or DP guarantee. Only trainable floating-point parameters
are aggregated. Models used here have no mutable training-time buffers.
"""
import math
import torch


def trainable(model):
    return {n:p for n,p in model.named_parameters() if p.requires_grad}


def snapshot(model):
    return {n:p.detach().clone() for n,p in trainable(model).items()}


@torch.no_grad()
def restore(model,state):
    params=trainable(model)
    if params.keys()!=state.keys():
        raise ValueError("parameter key mismatch")
    for n,p in params.items():
        p.copy_(state[n])


def weighted_mean(states,weights):
    if not states or len(states)!=len(weights) or any(not math.isfinite(w) or w<0 for w in weights) or abs(sum(weights)-1)>1e-7:
        raise ValueError("invalid aggregation weights")
    if any(s.keys()!=states[0].keys() for s in states):
        raise ValueError("parameter key mismatch")
    for s in states:
        for k,v in s.items():
            if v.shape!=states[0][k].shape or v.dtype!=states[0][k].dtype or not torch.isfinite(v).all():
                raise ValueError("incompatible or nonfinite aggregation tensor")
    return {k:sum(s[k]*w for s,w in zip(states,weights)) for k in states[0]}


class FederatedTrainer:
    def __init__(self,model,weights,method="fedavg",local_steps=1,lr=1e-3,
                 server_lr=1e-3,prox_mu=0.,clip=0.,local_optimizer="sgd"):
        if method not in ("fedavg","fedprox","fedadam","fedsgd") or local_steps<1 or not all(math.isfinite(x) for x in (lr,server_lr,prox_mu,clip)) or lr<=0 or server_lr<=0 or prox_mu<0 or clip<0:
            raise ValueError("invalid optimizer configuration")
        if method=="fedsgd" and local_steps!=1:
            raise ValueError("FedSGD requires one gradient per client per round")
        if method!="fedprox" and prox_mu:
            raise ValueError("prox_mu requires FedProx")
        if local_optimizer not in ("sgd","adam"):
            raise ValueError("unknown local optimizer")
        self.model=model
        self.weights=list(weights)
        weighted_mean([{"check":torch.tensor(0.)} for _ in self.weights],self.weights)
        self.method,self.local_steps,self.lr=method,local_steps,lr
        self.prox_mu,self.clip,self.local_optimizer=prox_mu,clip,local_optimizer
        self.server=torch.optim.Adam(list(trainable(model).values()),lr=server_lr) if method=="fedadam" else None
        self.server_lr=server_lr

    def round(self,loss_fn):
        start=snapshot(self.model)
        params=trainable(self.model)
        ends,losses=[],[]
        for cid,w in enumerate(self.weights):
            restore(self.model,start)
            optimizer=(torch.optim.SGD if self.local_optimizer=="sgd" else torch.optim.Adam)(params.values(),lr=self.lr)
            for step in range(self.local_steps):
                optimizer.zero_grad(set_to_none=True)
                loss=loss_fn(self.model,cid,step)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite loss")
                losses.append(float(loss.detach()))
                if self.method=="fedprox":
                    loss=loss+.5*self.prox_mu*sum((p-start[n]).square().sum() for n,p in params.items())
                loss.backward()
                if self.method!="fedsgd" and self.clip:
                    torch.nn.utils.clip_grad_norm_(params.values(),self.clip,error_if_nonfinite=True)
                if self.method=="fedsgd":
                    ends.append({n:(p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n,p in params.items()})
                else:
                    optimizer.step()
            if self.method!="fedsgd":
                ends.append(snapshot(self.model))
        target=weighted_mean(ends,self.weights)
        restore(self.model,start)
        if self.method=="fedsgd":
            for n,p in params.items():
                p.grad=target[n]
            if self.clip:
                torch.nn.utils.clip_grad_norm_(params.values(),self.clip,error_if_nonfinite=True)
            with torch.no_grad():
                for p in params.values(): p.add_(p.grad,alpha=-self.server_lr)
        elif self.method=="fedadam":
            self.server.zero_grad(set_to_none=True)
            for n,p in params.items(): p.grad=start[n]-target[n]
            self.server.step()
        else:
            restore(self.model,target)
        if any(not torch.isfinite(p).all() for p in params.values()):
            raise FloatingPointError("nonfinite model")
        return sum(w*sum(losses[i*self.local_steps:(i+1)*self.local_steps])/self.local_steps for i,w in enumerate(self.weights))
