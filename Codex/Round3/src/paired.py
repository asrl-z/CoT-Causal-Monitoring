"""Small-sample inference for independent bottom-item scores."""
from analyze import *
def sign_p(a):
    # One-sided under the symmetric sign null, including all ties.
    x=np.array([q for q in a if q!=0]);assert len(x)<=20
    v=np.array([0.])
    for q in x:v=np.concatenate([v+q,v-q])
    return float(np.mean(v>=x.sum()-1e-12))
def holm(d):
    order=sorted(d,key=d.get);mx=0;out={}
    for j,k in enumerate(order):
        mx=max(mx,min(1.,(len(order)-j)*d[k]));out[k]=mx
    return out
def estimate(z):
    return dict(mean=avg(z),ci=boot(z),above=sum(v>0 for v in z),below=sum(v<0 for v in z))
