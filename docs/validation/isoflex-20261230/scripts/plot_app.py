"""Plot an app recording of the ISO-Flex test: whole run, and all pulses overlaid. Usage: python plot_app.py <file.h5> <out.png>"""
import sys
import h5py
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
with h5py.File(sys.argv[1]) as f:
    fs = float(f.attrs["sample_rate_hz"]); m = f["signals/actual_stim_monitor_V"][0]; o = f["signals/ai_raw_V"][0]
    print("armed config:", f["events/armed_controller_configs"][:]); print("modes:", f["events/mode_changes"][:])
M = np.flatnonzero((m[1:] > 1) & (m[:-1] <= 1)) + 1
w = [(np.argmax(m[i + 1:i + 200] < 2) + 1) / fs * 1e3 for i in M]  # +1: the first sample can sit on the rising edge
h = [np.median(o[i + 4:i + int(k * fs / 1e3) - 2]) for i, k in zip(M, w)]
print(f"{M.size} pulses; width {min(w):.2f}-{max(w):.2f} ms; output plateau {np.mean(h):.3f} V ({min(h):.3f}-{max(h):.3f}); gaps ms", np.round(np.diff(M) / fs * 1e3).astype(int))
C1, C2 = "#2a6fbb", "#d1602b"
fig, ax = plt.subplots(2, 2, figsize=(12, 6.5), sharex="col", gridspec_kw={"width_ratios": [2, 1]})
t = np.arange(m.size) / fs; k = np.arange(-20, 61); tk = k / fs * 1e3
for r, (x, c, name) in enumerate([(m, C1, "Trigger, AI7 (V)"), (o, C2, "ISO-Flex output, AI0 (V)")]):
    ax[r, 0].plot(t, x, color=c, lw=.8); ax[r, 0].set_ylabel(name)
    for i in M: ax[r, 1].plot(tk, x[i + k], color=c, lw=.8, alpha=.4)
    for a in ax[r]: a.spines[["top", "right"]].set_visible(False); a.grid(alpha=.2)
ax[0, 0].set_title(f"Whole recording: {M.size} pulses"); ax[0, 1].set_title("All pulses overlaid")
ax[1, 0].set_xlabel("Time (s)"); ax[1, 1].set_xlabel("Time from trigger (ms)")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=130)
