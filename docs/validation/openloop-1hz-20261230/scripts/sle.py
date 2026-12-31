import numpy as np,h5py
from scipy.signal import find_peaks,butter,sosfiltfilt
from scipy.stats import mannwhitneyu
S="/private/tmp/claude-502/s/827712616481/scratchpad/"; np.set_printoptions(precision=2,suppress=True,linewidth=170); F=2000
sos=butter(2,(1,80),"band",fs=F,output="sos"); t=np.load(S+"ol_t.npy")
b=np.load(S+"base.npz"); D={"baseline":sosfiltfilt(sos,b["x2"].astype(float)),"open1hz":np.load(S+"ol_lf.npy").astype(float)}
def sle(lf,h):
    p,_=find_peaks(np.abs(lf),height=h,distance=200); p=p/F; o=[]; i=0
    while i<p.size:
        if ((p>=p[i])&(p<p[i]+5)).sum()>=8:
            j=i
            while j+1<p.size and ((p>p[j])&(p<=p[j]+10)).sum()>=2: j+=1
            o.append((p[i],p[j])); i=j+1
        else: i+=1
    return p,o
E={}
for h in (.08,.12):
    for k,lf in D.items():
        p,o=sle(lf,h); T=lf.size/F; prev=None; print(f"\n{k}, threshold {h} mV, length {T:.0f} s")
        for a,z in o:
            q=p[(p>=a)&(p<=z)]; seg=lf[int(a*F):int(z*F)]; win=lf[int(a*F):int(min(a+60,T)*F)]
            print(f"  {a:7.1f}-{z:7.1f}{' (cut by file)' if a<3 or z>T-10 else ''} dur {z-a:5.0f} s  onset-to-onset {(a-prev) if prev else float('nan'):5.0f}  quiet before {(a-pe) if prev else float('nan'):5.0f}  discharges {q.size}  rate 1st min {((q<a+60).sum()/min(60,z-a)):.2f}/s  p2p {np.ptp(seg):.2f} mV  median disch {np.median(np.abs(lf[(q*F).astype(int)])):.3f}  line length/s {np.abs(np.diff(win)).sum()/60:.1f}  pulses inside {((t>=a)&(t<=z)).sum() if k=='open1hz' else 0}"); prev,pe=a,z
        if h==.08: E[k]=(p,o)
# phase locking: stimulation vs the same clock continued after it stopped
p,o=E["open1hz"]; tv=np.r_[t,t[-1]+np.arange(1,600)]
def ph(q): i=np.searchsorted(tv,q,side="right")-1; return q-tv[i]
print("\nDischarge time after the last (or virtual) pulse, 100 ms bins")
for n,lo,hi in (("stim on",0,931),("stim neg 249-931",249,931),("stim off",932,1503)):
    q=np.concatenate([p[(p>=a)&(p<=z)&(p>lo)&(p<hi)] for a,z in o]); f=ph(q); R=abs(np.exp(2j*np.pi*f).mean()); 
    rng=np.random.default_rng(0); null=[]
    for _ in range(2000):  # shift each event as a block, keeps its rhythm
        g=np.concatenate([ (ph(p[(p>=a)&(p<=z)&(p>lo)&(p<hi)])+rng.random())%1 for a,z in o]); null.append(abs(np.exp(2j*np.pi*g).mean()))
    print(f"  {n:18s} n={q.size} hist {np.histogram(f,np.arange(0,1.01,.1))[0]}  R={R:.3f}  p(block shift)={(np.sum(np.array(null)>=R)+1)/2001:.3f}")
q=np.concatenate([p[(p>=a)&(p<=z)&(p<931)] for a,z in o]); print("  first 200 ms, 20 ms bins, stim on:",np.histogram(ph(q),np.arange(0,.201,.02))[0])
np.savez(S+"sle.npz",**{k+"_"+n:np.array(v) for k,(a,c) in E.items() for n,v in (("p",a),("o",c))})
