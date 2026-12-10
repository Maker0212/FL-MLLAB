"""Sample from a local Stable Diffusion model with an exported portable LoRA adapter."""
import argparse
from pathlib import Path
import torch
from .lora_core import attach_lora,layers,set_adapter
from .model_identity import fingerprint,COMPONENTS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--adapter",type=Path,required=True)
    p.add_argument("--prompt",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--steps",type=int,default=25)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    a=p.parse_args()
    if a.out.exists() or a.steps<1: p.error("new output file and positive steps required")
    from diffusers import StableDiffusionPipeline
    ck=torch.load(a.adapter,map_location="cpu",weights_only=True)
    if ck.get("model_sha256")!=fingerprint(a.model,COMPONENTS): p.error("adapter model fingerprint mismatch")
    pipe=StableDiffusionPipeline.from_pretrained(a.model,local_files_only=True,use_safetensors=True,torch_dtype=torch.float32).to(a.device)
    attach_lora(pipe.unet,ck["rank"],ck["seed"],exact=ck["aggregation"] in ("exact","fedex"),expect_sd=True)
    set_adapter(pipe.unet,ck["adapter"])
    with torch.no_grad():
        for n,m in layers(pipe.unet).items():
            if m.delta is not None: m.delta.copy_(ck["delta"][n])
        img=pipe(a.prompt,num_inference_steps=a.steps,generator=torch.Generator(device=a.device).manual_seed(a.seed)).images[0]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    img.save(a.out)

if __name__=="__main__":main()
