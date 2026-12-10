"""Explicit shared/private interface for the existing U-Net middle-block baseline."""
import math
import torch
def private_key(k):return k.startswith('mid_block.')
def split(state):
    return ({k:v.detach().cpu().clone() for k,v in state.items() if not private_key(k)},
            {k:v.detach().cpu().clone() for k,v in state.items() if private_key(k)})
def merge(shared,private):
    if set(shared)&set(private) or any(private_key(k) for k in shared) or any(not private_key(k) for k in private):
        raise ValueError("invalid shared/private key partition")
    return {**shared,**private}
def aggregate(uploads,weights):
    if not uploads or len(uploads)!=len(weights) or any(not math.isfinite(w) or w<0 for w in weights) or abs(sum(weights)-1)>=1e-12:
        raise ValueError('invalid aggregation weights')
    if any(set(u)!=set(uploads[0]) for u in uploads): raise ValueError('upload keys mismatch')
    if any(private_key(k) for u in uploads for k in u): raise ValueError('Private parameters crossed server interface')
    if any(v.shape!=uploads[0][k].shape or v.dtype!=uploads[0][k].dtype or not torch.isfinite(v).all() for u in uploads for k,v in u.items()):
        raise ValueError('invalid upload tensor')
    out={k:torch.zeros_like(v) for k,v in uploads[0].items()}
    for u,w in zip(uploads,weights):
        for k in out:out[k].add_(u[k],alpha=float(w))
    return out
def selfcheck(initial):
    s,p=split(initial);combined=merge(s,p)
    assert set(combined)==set(initial) and all(torch.equal(combined[k],v) for k,v in initial.items())
    assert all(combined[k].data_ptr()!=v.data_ptr() for k,v in initial.items())
    tiny=[{'weight':torch.tensor([1.,3.])},{'weight':torch.tensor([5.,7.])}]
    assert torch.equal(aggregate(tiny,[.25,.75])['weight'],torch.tensor([4.,6.]))
    blocked=False
    try:aggregate([{'mid_block.test':torch.zeros(1)}],[1.])
    except ValueError:blocked=True
    assert blocked
    # Interleaving two optimizers referencing one loaded tensor must not share momentum.
    q=torch.nn.Parameter(torch.tensor([0.]));opts=[torch.optim.Adam([q],lr=.1) for _ in range(2)]
    values=[torch.tensor([0.]),torch.tensor([3.])]
    for cid in [0,1,0]:
        with torch.no_grad():q.copy_(values[cid])
        opts[cid].zero_grad();(q-(1 if cid==0 else -2)).square().sum().backward();opts[cid].step();values[cid]=q.detach().clone()
    assert [int(opt.state[q]['step']) for opt in opts]==[2,1]
    assert opts[0].state[q]['exp_avg'].data_ptr()!=opts[1].state[q]['exp_avg'].data_ptr()
    assert not torch.equal(opts[0].state[q]['exp_avg'],opts[1].state[q]['exp_avg'])
    return {'roundtrip_exact':True,'clones_not_aliases':True,'weighted_aggregate':True,'private_upload_rejected':True,'interleaved_adam_states_separate':True}
