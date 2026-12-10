"""Prepare local image-caption-domain data for SD LoRA without downloading weights.

CSV columns: image (relative to --root), caption, domain. Only authorized data.
This portable cache samples one VAE latent per image, unlike the historical cache.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from .model_identity import fingerprint,COMPONENTS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resolution",type=int,default=512)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    a=p.parse_args()
    if a.resolution<64 or a.resolution%8 or a.batch<1 or a.out.suffix!=".npz" or a.out.exists(): p.error("invalid resolution/batch or existing/non-NPZ output")
    from PIL import Image
    from torchvision import transforms as T
    from diffusers import AutoencoderKL
    from transformers import CLIPTokenizer,CLIPTextModel
    with a.manifest.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    if not rows or any(not all(r.get(k) for k in ("image","caption","domain")) for r in rows): p.error("CSV requires image, caption, domain")
    root=a.root.resolve()
    paths=[(root/r["image"]).resolve() for r in rows]
    if any(not x.is_relative_to(root) or not x.is_file() for x in paths): p.error("image must exist inside data root")
    transform=T.Compose([T.Resize(a.resolution),T.CenterCrop(a.resolution),T.ToTensor(),T.Normalize([.5]*3,[.5]*3)])
    model_id=fingerprint(a.model,COMPONENTS)
    torch.manual_seed(a.seed)
    vae=AutoencoderKL.from_pretrained(a.model/"vae",local_files_only=True,use_safetensors=True).to(a.device).eval()
    latent=[]
    with torch.no_grad():
        for i in range(0,len(rows),a.batch):
            x=[]
            for path in paths[i:i+a.batch]:
                with Image.open(path) as im: x.append(transform(im.convert("RGB")))
            latent.append((vae.encode(torch.stack(x).to(a.device)).latent_dist.sample()*vae.config.scaling_factor).cpu().numpy())
    del vae
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    tok=CLIPTokenizer.from_pretrained(a.model/"tokenizer",local_files_only=True)
    encoder=CLIPTextModel.from_pretrained(a.model/"text_encoder",local_files_only=True,use_safetensors=True).to(a.device).eval()
    embeds=[]
    with torch.no_grad():
        for i in range(0,len(rows),a.batch):
            tokens=tok([r["caption"] for r in rows[i:i+a.batch]],padding="max_length",truncation=True,max_length=tok.model_max_length,return_tensors="pt")
            embeds.append(encoder(tokens.input_ids.to(a.device))[0].cpu().numpy())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("xb") as f:
        np.savez_compressed(f,latents=np.concatenate(latent),embeddings=np.concatenate(embeds),domains=np.asarray([r["domain"] for r in rows]),model_sha256=np.asarray(model_id))

if __name__=="__main__": main()
