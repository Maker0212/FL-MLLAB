"""CPU metrics. Raw cubic KID, stratified mixture target, explicit estimator."""
import numpy as np

def kernel(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    return (x@y.T/x.shape[1]+1.)**3

def offdiag(k):
    assert k.shape[0]==k.shape[1] and len(k)>1
    return float((k.sum()-np.trace(k))/(len(k)*(len(k)-1)))

def kid(x,y):return offdiag(kernel(x,x))+offdiag(kernel(y,y))-2*float(kernel(x,y).mean())

def mixture_kid(x,f,t,p):
    return offdiag(kernel(x,x))+p*p*offdiag(kernel(f,f))+(1-p)**2*offdiag(kernel(t,t))+2*p*(1-p)*float(kernel(f,t).mean())-2*(p*float(kernel(x,f).mean())+(1-p)*float(kernel(x,t).mean()))

def unit(x):
    x=np.asarray(x,dtype=np.float64);return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def knn(x,reference,labels,k=5):
    r=unit(reference);labels=np.asarray(labels);classes=np.unique(labels);out=[]
    for batch in np.array_split(unit(x),max(1,(len(x)+127)//128)):
        top=np.argsort(-(batch@r.T),axis=1,kind='stable')[:,:k]
        votes=np.stack([(labels[top]==c).sum(1) for c in classes],axis=1)
        out.extend(classes[votes.argmax(1)])
    return np.asarray(out)

def recall(real,generated,k=3):
    # Standard manifold-recall geometry: neighborhoods of generated feature points.
    # Euclidean distances in raw Inception feature space, not normalized classifier space.
    g=np.asarray(generated,dtype=np.float64);r=np.asarray(real,dtype=np.float64)
    gg=np.maximum((g*g).sum(1)[:,None]+(g*g).sum(1)[None,:]-2*g@g.T,0)
    np.fill_diagonal(gg,np.inf);radius=np.partition(gg,k-1,axis=1)[:,k-1]
    # Exact duplicate centers have zero radius; exclude those degenerate balls.
    distances=np.maximum((r*r).sum(1)[:,None]+(g*g).sum(1)[None,:]-2*r@g.T,0)
    return float(((distances<=radius[None,:]) & (radius[None,:]>1e-12)).any(1).mean())
