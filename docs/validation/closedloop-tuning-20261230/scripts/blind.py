import sys,glob,h5py,numpy as np
sys.path.insert(0,"."); from controllers import CausalEnvelope
np.set_printoptions(precision=1,suppress=True,linewidth=170)
print("z after the masked part ends (mask = pulse + 5 ms), by ms; median / 95% / max; ref = just before pulse")
for p in ("160130","160331","160628"):
    f=h5py.File(glob.glob(f"recordings/20261230_{p}*.h5")[0]); x=f["signals/electrode_mV"][0].astype(float); q=np.abs(f["signals/actual_stim_monitor_V"][0])>1.25
    i=np.arange(q.size); st=i-np.maximum.accumulate(np.where(q,i,-10**9))<=100
    e=CausalEnvelope(20000); e.baseline=(.00497,.001843); e.feature_recovery_samples=0
    z=(e.process(x,0,np.ones(x.size,bool),st)-.00497)/.001843
    M=np.flatnonzero(st[:-1]&~st[1:])+1; M=M[(M>4000)&(M+5000<x.size)]
    print(p,M.size,"ref",np.nanpercentile([np.nanmax(z[m-1000:m-200]) for m in M],[50,95]))
    for a in (0,5,10,15,20,25,30,40,60,100,150):
        v=np.array([np.nanmax(z[m+a*20:m+a*20+200]) for m in M]); print("  %3d-%3d ms"%(a,a+10),np.array([np.median(v),np.percentile(v,95),v.max()]),"above 8: %.0f%%"%(100*(v>=8).mean()))
