import h5py,numpy as np,itertools,sys
from scipy.signal import find_peaks,butter,sosfiltfilt
from numba import njit
sys.path.insert(0,"."); from controllers import CausalEnvelope
fs=20000; x=h5py.File("recordings/20261230_151736_baseline.h5")["signals/electrode_mV"][0].astype(float); N=x.size
b=np.load("/private/tmp/claude-502/s/827712616481/scratchpad/base.npz"); lf=b["lf"]; pk,_=find_peaks(np.abs(lf),height=.12,distance=200); pk=pk/2000
fast=[a for a in pk if ((pk>=a)&(pk<a+5)).sum()>=15]; on=[a for k,a in enumerate(fast) if k==0 or a-fast[k-1]>30][1:]
quiet=[(150,315),(510,630),(900,945),(965,995)]  # s, no fast discharges
qs=sum(b-a for a,b in quiet); print("onsets s",np.round(on,2),"| spikes >0.12 mV in quiet",sum(((pk>=a)&(pk<b)).sum() for a,b in quiet),"in",qs,"s")
@njit
def rule(z,hi,lo,start,blind0,blind1):
    out=[]; armed=True; b0=-1; b1=-1
    for i in range(start,z.size):
        if b0<=i<b1: continue
        if armed and z[i]>=hi: 
            out.append(i); armed=False
            if i>=b1: b0=i+blind0; b1=i+blind1
        elif (not armed) and z[i]<=lo: armed=True
    return out
def score(P):
    P=np.array(P)/fs; fp=sum(((P>=a)&(P<b)).sum() for a,b in quiet)/qs*60
    lat=[(P[P>=o-.05][0]-o) if (P>=o-.05).any() else 99 for o in on]; n=[((P>=o-.05)&(P<o+60)).sum() for o in on]; return fp,lat,n
cals=(200,560,970)
if __name__=="__main__":
  for band in ((100,250),(150,400),(200,500),(50,200)):
    e=CausalEnvelope(fs,band); env=np.empty(N); st=fs*2; e.baseline=(0,1)
    for a in range(0,N,2000000): env[a:a+2000000]=e.process(x[a:a+2000000],a,np.ones(min(2000000,N-a),bool))
    rec=e.feature_recovery_samples; env=np.nan_to_num(env,nan=0.0)
    np.save(f"/private/tmp/claude-502/s/827712616481/scratchpad/env_{band[0]}_{band[1]}.npy",env.astype(np.float32))
    print("\nband",band,"blind after a pulse %.0f ms"%(rec/20+6))
    for hi in (3,4,5,6,8,10,15,20):
        for lo in (1.5,):
            row=[score(rule((env-env[c*fs:(c+10)*fs].mean())/env[c*fs:(c+10)*fs].std(),hi,lo,fs*2,17*20,23*20+rec)) for c in cals]
            print(f" upper {hi:>2} lower {lo}: quiet pulses/min "+"/".join(f"{r[0]:.1f}" for r in row)+"  latency s (worst cal per event) "+" ".join(f"{max(r[1][k] for r in row):.3f}" for k in range(4))+"  pulses in first 60 s "+" ".join(f"{min(r[2][k] for r in row)}-{max(r[2][k] for r in row)}" for k in range(4)))
