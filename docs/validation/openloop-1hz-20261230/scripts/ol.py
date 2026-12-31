import h5py,glob,json,numpy as np,sys
sys.path.insert(0,"."); from controllers import CausalEnvelope
from scipy.signal import find_peaks,butter,sosfiltfilt
np.set_printoptions(precision=2,suppress=True,linewidth=180); fs=20000
f=h5py.File(glob.glob("recordings/*_open1hz.h5")[0]); x=f["signals/electrode_mV"][0].astype(float); q=np.abs(f["signals/actual_stim_monitor_V"][0])>1.25
print({k:(v if np.size(v)<4 else "..") for k,v in f.attrs.items() if len(str(v))<80}); print("dur min",x.size/fs/60,"gaps",len(f["events/gaps"]) if "events/gaps" in f else list(f["events"]))
for r in f["events/armed_controller_configs"][:]: print("armed",r["sample_offset"]/fs,r["controller_id"],r["settings_json"][:330])
print("modes",[(round(m["sample_offset"]/fs,1),int(m["mode"])) for m in f["events/mode_changes"][:]])
M=np.flatnonzero(q[1:]&~q[:-1])+1; t=M/fs; print("pulses",M.size,"first/last s",t[0],t[-1]); g=np.flatnonzero(np.diff(t)>1.5); print("pauses",[(round(t[i],1),round(t[i+1],1)) for i in g])
A=np.array([ (lambda s:s[np.argmax(abs(s))])(x[i:i+24]-np.median(x[i-200:i-10])) for i in M]); c=np.r_[0,np.flatnonzero((np.sign(A[1:])!=np.sign(A[:-1]))|(abs(np.diff(A))>1.5))+1,A.size]
print("artefact steps (from s, to s, n, median mV):"); [print("  %.1f-%.1f %d %.1f"%(t[a],t[b-1],b-a,np.median(A[a:b]))) for a,b in list(zip(c[:-1],c[1:]))[:60]]
i=np.arange(q.size); st=i-np.maximum.accumulate(np.where(q,i,-10**9))<=100
y=x.copy(); y[st]=np.nan; ok=~np.isnan(y); y=np.interp(i,i[ok],x[ok]); np.save("/private/tmp/claude-502/s/827712616481/scratchpad/ol_t.npy",t)
from scipy.signal import decimate
d=decimate(y,10,ftype="fir",zero_phase=True).astype(np.float32); np.save("/private/tmp/claude-502/s/827712616481/scratchpad/ol_x.npy",d)
lf=sosfiltfilt(butter(2,(1,80),"band",fs=2000,output="sos"),d); np.save("/private/tmp/claude-502/s/827712616481/scratchpad/ol_lf.npy",lf.astype(np.float32))
for h in (.08,.12,.2):
    p,_=find_peaks(np.abs(lf),height=h,distance=200); print("discharges/10 s, >",h,np.histogram(p/2000,np.arange(0,d.size/2000+10,10))[0].tolist())
print("artefact residue in filtered trace, median |lf| peak 5-60 ms after pulse",np.median([np.abs(lf[int(k*2000)+10:int(k*2000)+120]).max() for k in t[:-1]]),"| 400-455 ms",np.median([np.abs(lf[int(k*2000)+800:int(k*2000)+910]).max() for k in t[:-1]]))
