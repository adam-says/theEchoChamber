import h5py,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fs=20000; np.set_printoptions(precision=2,suppress=True,linewidth=170)
R={"EC":"20261230_160130_stimCalibration_EC","rule":"20261230_160331_testClosedLoop","pid":"20261230_160628_testClosedLoop"}
fig,ax=plt.subplots(3,2,figsize=(13,9))
for r,(n,p) in enumerate(R.items()):
    f=h5py.File(f"recordings/{p}.h5"); x=f["signals/electrode_mV"][0].astype(float); q=f["signals/actual_stim_monitor_V"][0]; first=int(f.attrs["first_ai_sample_index"])
    M=np.flatnonzero((q[1:]>1)&(q[:-1]<=1))+1; M=M[(M>2000)&(M+8000<x.size)]
    S=np.array([x[i-1000:i+8000]-np.median(x[i-1000:i-20]) for i in M]); m=np.median(S,0); sd=S[:,:980].std()
    print("\n",n,M.size,"pulses; median response mV at ms:",{k:round(float(m[1000+int(k*20)]),2) for k in (0,.2,.5,1,1.5,2,3,5,7,10,15,20,30,50,100,200)})
    late=np.abs(m)>.1; print(" median response stays above 0.1 mV until ms",(np.flatnonzero(late)[-1]-1000)/20 if late.any() else None)
    s=f["events/action_stages"][:]
    if n!="EC":
        w=s[(s["stage"]==b"ao_commit")|(s["stage"]==b"ao_cancelled")]; src=w["source_sample_index"].astype(np.int64)-first; last=np.array([ (k-M[M<=k][-1])/20 if (M<=k).any() else 1e9 for k in src])
        print(" requests:",w.size,"decision made within 50 ms after a pulse edge:",(last<50).sum(),"; within 200:",(last<200).sum(),"; ms since last pulse:",np.sort(last)[:30])
        d=f["diagnostics/controller_blocks"][:]; b=np.array([k//200 for k in M]); Z=np.array([d["z_score"][k-3:k+12] for k in b if k>3 and k+12<d.size]); print(" median z in 10 ms blocks -3..+11 around pulses",np.nanmedian(Z,0))
    t=np.arange(-1000,8000)/20; 
    for a,l in ((0,(-5,30)),(1,(-50,400))): ax[r,a].plot(t,S.T,color="#2a6fbb",lw=.3,alpha=.25); ax[r,a].plot(t,m,color="#d1602b",lw=1.2); ax[r,a].set_xlim(l); ax[r,a].set_title(f"{n}, {M.size} pulses"); 
    ax[r,1].set_ylim(-1.5,1.5)
fig.tight_layout(); fig.savefig("/private/tmp/claude-502/s/827712616481/scratchpad/cl.png",dpi=75)
