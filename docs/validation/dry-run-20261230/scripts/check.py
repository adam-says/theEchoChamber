"""Compare intended, fired and physical pulses in each dry-run recording."""
import sys
from pathlib import Path
import h5py
import numpy as np

for path in sorted(Path(sys.argv[1]).glob("*dryrun*.h5")):
    with h5py.File(path) as f:
        fs = float(f.attrs["sample_rate_hz"]); ms = 1000 / fs; first = int(f.attrs["first_ai_sample_index"])
        want, fired, ai7 = (f["signals/" + k][0] for k in ("ao_command_V", "ao_fired_V", "actual_stim_monitor_V"))
        ai0, ai1 = f["signals/ai_raw_V"][:]
        s = f["events/action_stages"][:]; gaps = f["events/sample_discontinuities"].shape[0]
    up = lambda x: np.flatnonzero((x[1:] > 1) & (x[:-1] <= 1)) + 1
    W, F, M, A1 = map(up, (want, fired, ai7, ai1))
    print(f"\n{path.name}: {ai7.size / fs:.0f} s, gaps {gaps}")
    print(f"  intended {W.size}, fired {F.size}, seen on AI7 {M.size}, on AI1 {A1.size}")
    print(f"  AI0: std {ai0.std() * 1e3:.3f} mV, range {ai0.min() * 1e3:.2f} to {ai0.max() * 1e3:.2f} mV")
    if not M.size:
        continue
    widths = np.array([np.count_nonzero(ai7[m - 1:m + 40] > 1) for m in M])
    peaks = np.array([ai7[m - 1:m + 10].max() for m in M])
    print(f"  AI7 samples above 1 V per pulse {dict(zip(*map(np.ndarray.tolist, np.unique(widths, return_counts=True))))}"
          f" ({ms:.3f} ms each); peak {peaks.min():.2f}-{peaks.max():.2f} V")
    near = np.concatenate([ai0[m - 2:m + 20] for m in M if m + 20 < ai0.size])
    print(f"  AI0 largest swing from its median around pulses: {np.abs(near - np.median(ai0)).max() * 1e3:.2f} mV")
    c = s[s["stage"] == b"ao_commit"]
    if c.size == M.size:  # one command, one edge: pair in order
        for col in ("latest_sample_index", "source_sample_index"):
            d = (M - (c[col].astype(np.int64) - first)) * ms
            print(f"  {col[:-13]} sample -> AI7: median {np.median(d):.2f}, p95 {np.percentile(d, 95):.2f}, "
                  f"min {d.min():.2f}, max {d.max():.2f} ms")
    else:
        print("  commits and edges differ:", c.size, M.size)
