import sys,json,h5py,numpy as np
S="/private/tmp/claude-502/s/827712616481/scratchpad"; sys.path[:0]=[".",S]
cid,st,mask,tag=sys.argv[1],json.loads(sys.argv[2]),sys.argv[3]=="1",sys.argv[4]
from controllers import build_controller,PulseActuator; from controllers.types import ControllerInput; from sweep import score,x as X,fs
f=h5py.File("recordings/20261230_160130_stimCalibration_EC.h5"); q=f["signals/actual_stim_monitor_V"][0]; r=f["signals/electrode_mV"][0]; M=np.flatnonzero((q[1:]>1.25)&(q[:-1]<=1.25))+1; T=np.median([r[i:i+200]-np.median(r[i-200:i-10]) for i in M[1:-1]],0)
x=X.copy(); stim=np.zeros(x.size,bool); c=build_controller(cid,fs,st); act=PulseActuator(pulse_duration_ms=1,refractory_s=.005); act.arm(); P=[]; canc=0; rate=[]; free=0; v=np.ones(200,bool)
# calibrate in the quiet stretch at 200 s, run from there
for a in range(195*fs,x.size-1000,200):
    R=c.step(ControllerInput(np.vstack((x[a:a+200],x[a:a+200])),a,fs,0,v,stim[a:a+200],("AI0","AI1"),("input_1","input_2"),a+199,"input",1))
    if not R.diagnostics.calibrated: continue
    A=act.process(R.action,first_sample_index=a,sample_count=200,sample_rate_hz=fs,armed=True,validity_mask=v,amplitude_v=5,generation=1,enforce_sample_interval=False); act.complete_preview()
    for g in A.pulse_plans:
        k=max(a+200+240,g.source_onset_sample_index+340)   # physical pulse, after this block
        if k<free: canc+=1; continue
        free=k+480; P.append(g.source_onset_sample_index); x[k:k+200]+=T
        if mask: stim[k:k+20+100]=True
P=np.array(P); np.save(f"{S}/pulses_{tag}.npy",P); fp,lat,n=score(P)
isi=np.diff(P)/20; print(tag,cid,st,"mask",mask,"| pulses",P.size,"cancelled busy",canc,"| quiet/min %.1f"%fp,"| latency s",np.round(lat,2),"| first 60 s",[int(k) for k in n],"| pulses <60 ms after the previous:",int((isi<60).sum()),flush=True)
