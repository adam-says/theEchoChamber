"""Replay a recorded closed-loop file through the real controllers, with and without the artefact mask (pulses stay where they were)."""
import sys,json,h5py,numpy as np
sys.path.insert(0,"."); from controllers import build_controller,PulseActuator
from controllers.types import ControllerInput
p,masked=sys.argv[1],sys.argv[2]=="1"; fs=20000
f=h5py.File(p); x=f["signals/electrode_mV"][:].astype(float); q=np.abs(f["signals/actual_stim_monitor_V"][0])>1.25
idx=np.arange(q.size); last=np.maximum.accumulate(np.where(q,idx,-10**9)); stim=(idx-last<=100) if masked else np.zeros(q.size,bool)
d=f["diagnostics/controller_blocks"][:]; M=np.flatnonzero(q[1:]&~q[:-1])+1
for r in f["events/armed_controller_configs"][:]:
    cid=r["controller_id"].decode(); st=json.loads(r["settings_json"])["controller_settings"]; o=int(r["sample_offset"]); md=f["events/mode_changes"][:]; e=[int(m["sample_offset"]) for m in md if m["sample_offset"]>o and m["mode"]==0][0]
    c=build_controller(cid,fs,st); base=(float(d["baseline_mean_mV"][o//200+5]),float(d["baseline_std_mV"][o//200+5])); c.envelope.baseline=base; c.envelope.calibration_reason="ready"
    n=0; rate=[]; act=PulseActuator(pulse_duration_ms=1,refractory_s=.005); act.arm(); req=[]
    for a in range(o,e,200):
        v=np.ones(200,bool); R=c.step(ControllerInput(x[:,a:a+200],a,fs,0,v,stim[a:a+200],("AI0","AI1"),("input_1","input_2"),a+199,"input",1))
        A=act.process(R.action,first_sample_index=a,sample_count=200,sample_rate_hz=fs,armed=True,validity_mask=v,amplitude_v=5,generation=1,enforce_sample_interval=False); act.complete_preview()
        req+=[g.source_onset_sample_index for g in A.pulse_plans] if hasattr(A.pulse_plans[0] if A.pulse_plans else None,"source_onset_sample_index") else []; rate.append(R.diagnostics.output_rate_hz)
    req=np.array(req); near=sum(((k-M>=0)&(k-M<4000)).any() for k in req)
    print(f"{p[-28:-3]} {cid} {json.dumps({k:st[k] for k in st if k in('kp','ki','kd','upper_z')})} {(e-o)/fs:.0f}s mask={masked}: requests {req.size} (within 200 ms after a pulse: {near}), mean rate {np.mean(rate):.2f} Hz, recorded pulses {((M>=o)&(M<e)).sum()}, baseline uV {base[0]*1e3:.1f}/{base[1]*1e3:.1f}")
