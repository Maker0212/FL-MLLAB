import argparse
import json
from pathlib import Path
import numpy as np
from . import fm,lora,drifting_demo
from .partitions import make_partition


def main():
    parser=argparse.ArgumentParser(description='Federated generative learning CPU verification')
    parser.add_argument('experiment',choices=['fm','drifting','lora','partition'])
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--npz',type=Path,help='LoRA arrays A, B, optional weights; no pickle')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.npz and args.experiment!='lora': parser.error('--npz is only for lora')
    if args.npz:
        with np.load(args.npz,allow_pickle=False) as d:
            result=lora.compare_factors(d['A'],d['B'],d['weights'] if 'weights' in d else None)
    elif args.experiment=='partition':
        labels=np.repeat(np.arange(5),40)
        rng=np.random.default_rng(args.seed)
        features=rng.normal(size=(len(labels),4))
        result={mode:make_partition(labels,4,mode,seed=args.seed,features=features if mode=='FS' else None)
                for mode in ['IID','Dirichlet','FS']}
    else:
        result={'fm':fm,'drifting':drifting_demo,'lora':lora}[args.experiment].demo(args.seed)
    out=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(out,encoding='utf-8')
    else: print(out,end='')


if __name__=='__main__': main()
