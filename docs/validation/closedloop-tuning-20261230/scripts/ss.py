import numpy as np
fs=20000; env=np.load("/private/tmp/claude-502/s/827712616481/scratchpad/env_100_250.npy").astype(float); T=env.size/fs
def events(z,hi):
    h=np.flatnonzero(z>=hi)/fs; o=[]; last=-9
    for t in h:
        if t-last>=.1: o.append(t); last=t
    return o
def trains(E,n,w,W,al):
    out=[]; d=[]; org=None
    for e in E+[T]:
        if org is not None:
            stop=max([org]+d[-1-al:][:1 if len(d)>al else 0])+W
            if stop<=e: out.append((org,stop)); org=None; d=[]
        if e==T: break
        d.append(e)
        if org is None and len(d)>=n and e-d[-n]<=w: org=e
    if org is not None: out.append((org,T))
    return out
C={c:(env[c*fs:(c+10)*fs].mean(),env[c*fs:(c+10)*fs].std()) for c in (200,560,970)}
for hi in (6,8,10):
    EV={c:[e for e in events((env-m)/s,hi) if e>130] for c,(m,s) in C.items()}
    print("hi",hi,"events/10 s from 300 s, cal 200:",np.histogram(EV[200],np.arange(300,1430,10))[0].tolist())
    for n,w in ((3,1),(3,2),(4,2)):
        for W,al in ((5,0),(5,1),(10,1),(10,2)):
            for c in C: r=trains(EV[c],n,w,W,al); print(f"{hi} start {n}/{w}s stop<={al}/{W}s cal {c} n={len(r)}:"," ".join("%.1f-%.0f"%t for t in r)[:260])
