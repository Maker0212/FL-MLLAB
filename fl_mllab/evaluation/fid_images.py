"""Clean-FID image-folder evaluator; requires separately installed clean-fid."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--real",type=Path,required=True)
    p.add_argument("--fake",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch",type=int,default=32)
    a=p.parse_args()
    if not a.real.is_dir() or not a.fake.is_dir() or a.batch<1:p.error("two image directories and positive batch required")
    from cleanfid import fid
    value=fid.compute_fid(str(a.real),str(a.fake),mode="clean",device=a.device,batch_size=a.batch,num_workers=0)
    print(json.dumps({"fid":float(value),"mode":"clean","note":"folder-to-folder FID; match sample count and reference protocol before comparison"},indent=2))

if __name__=="__main__":main()
