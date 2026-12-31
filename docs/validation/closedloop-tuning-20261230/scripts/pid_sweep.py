import sys,itertools,numpy as np; sys.argv=[""]; sys.path.insert(0,"/private/tmp/claude-502/s/827712616481/scratchpad")
from numba import njit,prange
from sweep import on,quiet,score,fs,cals
env=np.load("/private/tmp/claude-502/s/827712616481/scratchpad/env_100_250.npy").astype(np.float64); REC=3638
@njit
def pid(z,kp,ki,kd,tg,mx,start,rec):
    out=[]; I=0.; D=0.; prev=np.nan; al=.005/(.02+.005); b0=-1;b1=-1; ph=0.; burst=False; last=-10**9; inc_s=1/20000
    for a in range(start,z.size-200,200):
        bad=False; r=0.
        for j in (99,199):
            i=a+j
            if b0<=i<b1: D=0.;prev=np.nan;bad=True;continue
            m=z[i]
            if not np.isnan(prev): D+=al*((m-prev)/.005-D)
            e=m-tg; c=I+e*.005; u=kp*e+ki*c+kd*D; r=min(max(u,0.),mx)
            if not ((u>mx and e>0) or (u<0 and e<0)): I=c
            prev=m
        if bad or (a<b1 and a+200>b0): r=0.
        if r<=0: ph=0.;burst=False;continue
        inc=r*inc_s
        if not burst: ph=min(1-inc/2,max(0.,(a-last-1)*inc)); burst=True
        e2=ph+inc*200
        if np.floor(e2)>np.floor(ph):
            p=a+int(np.ceil((np.floor(ph)+1-ph)/inc))-1; out.append(p); last=p
            if p>=b1: b0=p+340; b1=p+460+rec
        ph=e2%1.
    return out
@njit(parallel=True)
def many(Z,G,rec):
    R=[[0] for _ in range(len(G)*Z.shape[0])]
    for q in prange(len(R)): g=G[q//Z.shape[0]]; R[q]=pid(Z[q%Z.shape[0]],g[0],g[1],g[2],g[3],2.,40000,rec)
    return R
Z=np.array([(env-env[c*fs:(c+10)*fs].mean())/env[c*fs:(c+10)*fs].std() for c in cals])
def show(G):
    G=np.array(G,float); R=many(Z,G,REC); L=[]
    for k,g in enumerate(G):
        s=[score(r) for r in R[k*3:k*3+3]]; L.append((g,[q[0] for q in s],[max(q[1][e] for q in s) for e in range(4)],[min(q[2][e] for q in s) for e in range(4)]))
    return L
def pr(l): g,q,lat,n=l; print("kp %.3g ki %.3g kd %.3g target %.3g: quiet/min %s  latency s %s  pulses in first 60 s (min) %s"%(*g,"/".join("%.1f"%v for v in q)," ".join("%.2f"%v for v in lat),n))
if __name__=="__main__":
    print("used on the rig:"); [pr(l) for l in show([(1,1,1,0),(.05,0,0,0)])]
    print("P only:"); [pr(l) for l in show([(kp,0,0,t) for t in(2,4,6,8,10) for kp in(.1,.5,2)])]
    L=show([(kp,ki,kd,t) for t in (4,6,8,10) for kp in (.1,.5,2) for ki in (0,.05,.5) for kd in (0,.01)])
    ok=[l for l in L if max(l[1])<=3]; ok.sort(key=lambda l:(-sum(l[3]),max(l[2]))); print("best of",len(L),"with <=3 quiet pulses/min in every calibration:"); [pr(l) for l in ok[:12]]
