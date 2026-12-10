"""Serial domain-federated Stable Diffusion LoRA training from a local latent cache.

Uses original attention adapters/aggregation. Portable data sampling and training
schedule differ from the historical DomainNet experiment. No weights distributed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .lora_core import attach_lora,adapter,set_adapter,merge_exact,merge_fedex,layers
from .federated import weighted_mean
from .model_identity import fingerprint,COMPONENTS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=["central","fl"],default="fl")
    p.add_argument("--aggregation",choices=["factor","exact","fedex"],default="factor")
    p.add_argument("--rounds",type=int,default=10)
    p.add_argument("--local-steps",type=int,default=5)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--rank",type=int,default=24)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    a=p.parse_args()
    if min(a.rounds,a.local_steps,a.batch,a.rank)<1 or a.lr<=0: p.error("positive training quantities required")
    if a.mode=="central" and a.aggregation!="factor": p.error("central uses factor training")
    from diffusers import UNet2DConditionModel,DDPMScheduler
    model_id=fingerprint(a.model,COMPONENTS)
    with np.load(a.cache,allow_pickle=False) as d:
        if 'model_sha256' not in d or d['model_sha256'].shape!=() or str(d['model_sha256'].item())!=model_id:
            p.error('cache model fingerprint mismatch; regenerate with sd_cache')
        lat=np.asarray(d["latents"],dtype=np.float32)
        emb=np.asarray(d["embeddings"],dtype=np.float32)
        domains=d["domains"]
    if lat.ndim!=4 or lat.shape[1]!=4 or emb.ndim!=3 or not (len(lat)==len(emb)==len(domains)) or domains.ndim!=1 or not len(lat) or not np.isfinite(lat).all() or not np.isfinite(emb).all():
        p.error("invalid latent cache")
    groups=[np.arange(len(lat))] if a.mode=="central" else [np.flatnonzero(domains==d) for d in np.unique(domains)]
    if a.mode=="fl" and len(groups)<2: p.error("federated mode needs at least two domains")
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    model=UNet2DConditionModel.from_pretrained(a.model/"unet",local_files_only=True,use_safetensors=True).to(a.device).eval()
    scheduler=DDPMScheduler.from_pretrained(a.model/"scheduler",local_files_only=True)
    if scheduler.config.prediction_type!="epsilon": p.error("epsilon-prediction models required")
    info=attach_lora(model,a.rank,a.seed,exact=a.aggregation in ("exact","fedex"),expect_sd=True)
    params=[x for x in model.parameters() if x.requires_grad]
    a.out.mkdir(parents=True,exist_ok=False)
    history=[]
    persistent=torch.optim.AdamW(params,lr=a.lr,weight_decay=0.) if a.mode=="central" else None
    for r in range(a.rounds):
        start=adapter(model)
        ends=[]; losses=[]
        for ids in groups:
            set_adapter(model,start)
            opt=persistent if persistent is not None else torch.optim.AdamW(params,lr=a.lr,weight_decay=0.)
            for step in range(a.local_steps):
                idx=rng.choice(ids,a.batch,replace=len(ids)<a.batch)
                z=torch.from_numpy(lat[idx]).to(a.device)
                text=torch.from_numpy(emb[idx]).to(a.device)
                eps=torch.randn_like(z)
                t=torch.randint(scheduler.config.num_train_timesteps,(len(z),),device=a.device)
                opt.zero_grad(set_to_none=True)
                pred=model(scheduler.add_noise(z,eps,t),t,encoder_hidden_states=text).sample
                loss=(pred.float()-eps).square().mean()
                if not torch.isfinite(loss): raise FloatingPointError("nonfinite diffusion loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
            ends.append(adapter(model))
        if a.aggregation=="exact":
            set_adapter(model,start)
            merge_exact(model,ends)
        elif a.aggregation=="fedex":
            set_adapter(model,start)
            merge_fedex(model,ends)
        else:
            set_adapter(model,weighted_mean(ends,[1/len(ends)]*len(ends)))
        history.append({"round":r+1,"loss":sum(losses)/len(losses),"examples":(r+1)*len(groups)*a.local_steps*a.batch})
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    result={"model_sha256":model_id,"adapter":{k:v.cpu() for k,v in adapter(model).items()},"delta":{k:m.delta.detach().cpu() for k,m in layers(model).items() if m.delta is not None},"rank":a.rank,"aggregation":a.aggregation,"seed":a.seed}
    torch.save(result,a.out/"adapter.pt")
    (a.out/"training.json").write_text(json.dumps({"config":config,"info":info,"history":history},indent=2))

if __name__=="__main__":main()
