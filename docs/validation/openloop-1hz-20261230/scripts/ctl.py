import numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import find_peaks
S="/private/tmp/claude-502/s/827712616481/scratchpad/"; F=2000; lf=np.load(S+"ol_lf.npy").astype(float); x=np.load(S+"ol_x.npy"); t=np.load(S+"ol_t.npy"); z=np.load(S+"sle.npz"); o=z["open1hz_o"]
tv=np.r_[t,t[-1]+np.arange(1,600)]; ins=lambda u:any(a<=u<=b for a,b in o)
i=np.flatnonzero(np.abs(lf)>1); print("samples >1 mV at s",np.unique(np.round(i/F,1))[:20])
for h in (.08,.12):
    p=find_peaks(np.abs(lf),height=h,distance=200)[0]/F
    print("threshold",h); 
    for a,b in o:
        k=tv[(tv>=a)&(tv<b)]; r=np.array([((p>u+.0)&(p<=u+.1)).any() for u in k]); s=np.array([((p>u+.5)&(p<=u+.6)).any() for u in k]); on=k<=931.2
        print(f"  event {a:.0f}: stim part: {on.sum()} pulses, discharge 0-100 ms after {100*r[on].mean() if on.any() else float('nan'):.0f}%, 500-600 ms after {100*s[on].mean() if on.any() else float('nan'):.0f}% | no stim: {(~on).sum()} s, {100*r[~on].mean() if (~on).any() else float('nan'):.0f}% / {100*s[~on].mean() if (~on).any() else float('nan'):.0f}%")
    k=np.array([u for u in t if not any(a-3<=u<=b+3 for a,b in o)]); print("  between events:",k.size,"pulses, discharge 0-100 ms after:",sum(((p>u)&(p<=u+.1)).any() for u in k))
g={"pulses during events":[u for u in t if ins(u)],"pulses between events":[u for u in t if not any(a-5<=u<=b+20 for a,b in o)],"no pulse, during later events":[u for u in tv[t.size:] if ins(u)]}
fig,ax=plt.subplots(2,1,figsize=(13,8),gridspec_kw={"height_ratios":[1.3,1]}); n=200; q=lf[:lf.size//n*n].reshape(-1,n); m=np.arange(len(q))/600
ax[0].fill_between(m,q.min(1),q.max(1),color="#2a6fbb",lw=.3); ax[0].set_ylim(-.5,.5); ax[0].axvspan(0,931.1/60,color="#d1602b",alpha=.13,lw=0); ax[0].text(.1,.43,"1 Hz stimulation, 0.3 mA (artefact removed)",color="#a8431a"); ax[0].axvspan(176/60,248.6/60,ymax=.05,color="#6b3fa0"); ax[0].text(177/60,-.44,"polarity reversed",color="#6b3fa0",fontsize=9)
for a,b in o: ax[0].text((a+b)/120,.35,f"{b-a:.0f} s",ha="center")
ax[0].set(xlabel="Time (min)",ylabel="AI0, 1-80 Hz (mV)",xlim=(0,25),title="Seizure-like events during and after 1 Hz stimulation, with duration")
p=find_peaks(np.abs(lf),height=.08,distance=200)[0]/F
for (l,u),c in zip(g.items(),("#d1602b","#2a6fbb","#8a8f98")):
    u=np.array(u); d=np.concatenate([p[(p>v)&(p<=v+1)]-v for v in u]); H=np.histogram(d,np.arange(0,1.01,.05))[0]/u.size*100; ax[1].step(np.arange(0,1000,50),H,where="post",label=f"{l} (n={u.size})",color=c,lw=2); print(l,np.round(H,1))
ax[1].set(xlabel="Time after pulse (ms)",ylabel="% of pulses followed\nby a discharge, per 50 ms",xlim=(0,950)); ax[1].legend(frameon=False)
for a in ax: a.spines[["top","right"]].set_visible(False)
fig.tight_layout(); import os; os.makedirs("docs/validation/openloop-1hz-20261230/scripts",exist_ok=True); fig.savefig("docs/validation/openloop-1hz-20261230/openloop1hz.png",dpi=100)
