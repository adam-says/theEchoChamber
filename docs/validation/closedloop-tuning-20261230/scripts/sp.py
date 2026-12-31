import sys,json,h5py,glob,numpy as np
sys.path.insert(0,"."); from controllers import build_controller; from controllers.types import ControllerInput
kind,hz,t0=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); fs=20000; v=np.ones(200,bool)
g=lambda p:h5py.File(glob.glob(f"recordings/20261230_{p}*.h5")[0])
c=build_controller("seizure_periodic",fs,{"frequency_hz":hz})
if kind=="base":
    x=g("151736")["signals/electrode_mV"][0].astype(float); f=g("160130"); q=f["signals/actual_stim_monitor_V"][0]; r=f["signals/electrode_mV"][0]; M=np.flatnonzero((q[1:]>1.25)&(q[:-1]<=1.25))+1; T=np.median([r[i:i+200]-np.median(r[i-200:i-10]) for i in M[1:-1]],0); st=np.zeros(x.size,bool); a0=(t0-5)*fs
else:
    f=g(kind); x=f["signals/electrode_mV"][0].astype(float); q=np.abs(f["signals/actual_stim_monitor_V"][0])>1.25; i=np.arange(q.size); st=i-np.maximum.accumulate(np.where(q,i,-10**9))<=100; a0=0; c.envelope.baseline=(.00497,.001843)
P=[]; tr=[]; on=False
for a in range(a0,x.size-1000,200):
    R=c.step(ControllerInput(np.vstack((x[a:a+200],)*2),a,fs,0,v,st[a:a+200],("AI0","AI1"),("input_1","input_2"),a+199,"input",1))
    for p in R.action.pulse_sample_indices:
        P.append(p)
        if kind=="base": k=max(a+440,p+340); x[k:k+200]+=T; st[k:k+120]=True
    s=R.diagnostics.state=="pulsing"
    if s!=on: tr.append(round(a/fs,1)); on=s
print(kind,hz,"Hz, calibrated at",t0,"s | pulses",len(P),"| trains (s)",[tuple(tr[i:i+2]) for i in range(0,len(tr),2)],flush=True); np.save(f"/private/tmp/claude-502/s/827712616481/scratchpad/sp_{kind}_{hz:g}_{t0}.npy",np.array(P))
