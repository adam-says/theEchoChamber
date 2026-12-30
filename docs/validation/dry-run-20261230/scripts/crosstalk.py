"""Is AI0 (grounded) affected by the pulse, does that retrigger Rule, and are 3-sample pulses really wider?"""
import sys
from pathlib import Path
import h5py
import numpy as np

np.set_printoptions(precision=2, suppress=True, linewidth=160)
for path in sorted(Path(sys.argv[1]).glob("*dryrun*.h5")):
    with h5py.File(path) as f:
        m, ai0 = f["signals/actual_stim_monitor_V"][0], f["signals/ai_raw_V"][0] * 1e3
        z = f["diagnostics/controller_blocks"]["z_score"][:]
    M = np.flatnonzero((m[1:] > 1) & (m[:-1] <= 1)) + 1
    M = M[(M > 100) & (M + 4000 < m.size)]
    print("\n" + path.name)
    print("  AI7 samples above 2.5 V per pulse:", np.unique([np.count_nonzero(m[i - 2:i + 40] > 2.5) for i in M], return_counts=True))
    wide = [i for i in M if np.count_nonzero(m[i - 2:i + 40] > 1) > 2][:3]
    for i in wide:
        print("  a 3-sample pulse (V):", m[i - 2:i + 5])
    seg = np.array([ai0[i - 5:i + 25] for i in M]) - np.median(ai0)
    print("  mean AI0 (mV), 5 samples before to 24 after the edge:\n   ", seg.mean(0))
    quiet = np.ones(ai0.size, bool)
    for i in M:
        quiet[i - 20:i + 200] = False
    print(f"  largest AI0 deviation: near pulses {np.abs(seg).max():.2f} mV, elsewhere {np.abs(ai0[quiet] - np.median(ai0)).max():.2f} mV")
    print("  pulse-to-pulse gaps (ms), smallest first:", np.sort(np.diff(M) / 20)[:10], f"median {np.median(np.diff(M) / 20):.0f}")
    if np.isfinite(z).any():
        b = M // 200
        print("  mean z in blocks -2..+8 after pulse:", np.nanmean([z[k - 2:k + 9] for k in b if k > 2 and k + 9 < z.size], axis=0), f"overall sd {np.nanstd(z):.2f}")
