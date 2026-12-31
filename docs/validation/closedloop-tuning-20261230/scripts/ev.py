import sys,glob,h5py,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"."); from controllers import CausalEnvelope
fs=20000; fig,ax=plt.subplots(3,1,figsize=(14,8))
for k,p in enumerate(("160130","160331","160628")):
    f=h5py.File(glob.glob(f"recordings/20261230_{p}*.h5")[0]); x=f["signals/electrode_mV"][0].astype(float); q=np.abs(f["signals/actual_stim_monitor_V"][0])>1.25
    i=np.arange(q.size); st=i-np.maximum.accumulate(np.where(q,i,-10**9))<=100; M=(np.flatnonzero(q[1:]&~q[:-1])+1)/fs
    e=CausalEnvelope(fs); e.baseline=(.00497,.001843); e.feature_recovery_samples=500; z=(e.process(x,0,np.ones(x.size,bool),st)-.00497)/.001843; z[:4000]=np.nan
    E=[]; 
    for h in np.flatnonzero(z>=8)/fs:
        if not E or h-E[-1]>=.1: E.append(h)
    E=np.array(E); near=np.array([ (t-M[M<=t][-1]) if (M<=t).any() else 99 for t in E]); T=x.size/fs
    stimt=np.zeros(int(T)+1,bool); stimt[M.astype(int)]=1; 
    print(p,"events per 10 s",np.histogram(E,np.arange(0,T+10,10))[0].tolist()); print("   pulses per 10 s",np.histogram(M,np.arange(0,T+10,10))[0].tolist())
    print("   time since last pulse, 50 ms bins to 1 s:",np.histogram(near,np.arange(0,1.05,.05))[0].tolist())
    y=np.where(st,np.nan,x-np.median(x)); a=int({"160130":84,"160331":104,"160628":56}[p]*fs); s=slice(a,a+12*fs,4); ax[k].plot(np.arange(a,a+12*fs,4)[:len(y[s])]/fs,y[s],lw=.5); [ax[k].axvline(t,color="r",lw=.4) for t in E if a/fs<t<a/fs+12]; ax[k].set_title(p+" while NOT stimulating; red = counted discharge")
fig.tight_layout(); fig.savefig(S:="/private/tmp/claude-502/s/827712616481/scratchpad/ev.png",dpi=70)
