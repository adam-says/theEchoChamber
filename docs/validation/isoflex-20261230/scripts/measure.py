"""Measure trigger and ISO-Flex output per pulse in a fire.py recording. Usage: python measure.py <file.npz> [plot.png]"""
import sys
import numpy as np
d = np.load(sys.argv[1]); fs = float(d["fs"]); t = d["trigger"] if "trigger" in d.files else d["ai7"]; o = d["ai0"]
w = round(float(d["width_ms"]) * fs / 1000)
up = np.flatnonzero((t[1:] > 1) & (t[:-1] <= 1)) + 1; base = np.median(o)
print(f"fired {int(d['pulses'])}, triggers seen {up.size}; AI0 baseline {base * 1e3:.1f} mV, sd {o[:5000].std() * 1e3:.1f} mV, extremes {o.min():.3f} / {o.max():.3f} V")
top = np.array([o[i + w // 2:i + w - 1].mean() - base for i in up]); trig = np.array([t[i + w // 2:i + w - 1].mean() for i in up])
print(f"trigger {trig.mean():.3f} V; output (second half of pulse) mean {top.mean():.4f}, min {top.min():.4f}, max {top.max():.4f} V")
half = top.mean() / 2 + base; on = o > half if top.mean() > 0 else o < half
rise = [np.argmax(on[i:]) / fs * 1e6 for i in up]; fall = [np.argmax(~on[i + int(r * fs / 1e6):]) / fs * 1e6 for i, r in zip(up, rise)]
print(f"trigger -> output half height: {np.mean(rise):.0f} us (max {np.max(rise):.0f}); output width at half height: {np.mean(fall):.0f} us ({np.min(fall):.0f}-{np.max(fall):.0f})")
if len(sys.argv) > 2:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True); x = np.arange(-30, 2 * w + 50)
    for i in up: ax[0].plot(x / fs * 1e3, t[i + x], lw=.8); ax[1].plot(x / fs * 1e3, o[i + x], lw=.8)
    ax[0].set_ylabel("trigger (V)"); ax[1].set_ylabel("AI0, ISO-Flex out (V)"); ax[1].set_xlabel("ms from trigger"); plt.tight_layout(); plt.savefig(sys.argv[2], dpi=80)
