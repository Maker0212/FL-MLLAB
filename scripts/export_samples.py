"""Convert NCHW [-1,1] samples.npy into an image folder for Clean-FID."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    x=np.load(a.samples,allow_pickle=False)
    if x.ndim!=4 or x.shape[1]!=3 or not len(x) or not np.isfinite(x).all():p.error("finite nonempty NCHW RGB samples required")
    a.out.mkdir(parents=True,exist_ok=False)
    for i,img in enumerate(np.rint((np.clip(x,-1,1)+1)*127.5).astype(np.uint8).transpose(0,2,3,1)):
        Image.fromarray(img).save(a.out/f"{i:06d}.png")

if __name__=="__main__":main()
