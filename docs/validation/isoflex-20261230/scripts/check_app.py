"""Pair every requested, fired and AI7 pulse with an ISO-Flex output pulse on AI0. Usage: python check_app.py <file.h5>"""
import sys
import h5py
import numpy as np
with h5py.File(sys.argv[1]) as f:
    fs = float(f.attrs["sample_rate_hz"]); first = int(f.attrs["first_ai_sample_index"])
    want, fired, ai7 = (f["signals/" + k][0] for k in ("ao_command_V", "ao_fired_V", "actual_stim_monitor_V"))
    ai0 = f["signals/ai_raw_V"][0]; s = f["events/action_stages"][:]; gaps = f["events/sample_discontinuities"].shape[0]
up = lambda x, th: np.flatnonzero((x[1:] > th) & (x[:-1] <= th)) + 1
o = ai0 - np.median(ai0)
W, F, M, O = up(want, 1), up(fired, 1), up(ai7, 1), up(o, 0.3)
print(f"{ai0.size / fs:.0f} s, gaps {gaps}; intended {W.size}, fired {F.size}, AI7 {M.size}, ISO-Flex output on AI0 {O.size}")
near = [np.abs(O - m).min() if O.size else 10**9 for m in M]
print("AI7 pulses without an output within 0.1 ms:", sum(n > 0.1e-3 * fs for n in near), "; outputs without an AI7 pulse:",
      sum(np.abs(M - i).min() > 0.1e-3 * fs for i in O) if M.size else O.size)
pk = np.array([o[m - 2:m + 6].max() for m in M]); area = np.array([o[m - 2:m + 6].sum() / fs * 1e6 for m in M])
print(f"output peak {pk.mean():.3f} V ({pk.min():.3f}-{pk.max():.3f}); area {area.mean():.1f} V.us ({area.min():.1f}-{area.max():.1f}); trigger peak {np.mean([ai7[m-1:m+4].max() for m in M]):.3f} V")
c = s[s["stage"] == b"ao_commit"]
if c.size == M.size:
    d = (M - (c["latest_sample_index"].astype(np.int64) - first)) * 1e3 / fs
    print(f"newest sample -> AI7: median {np.median(d):.2f}, p95 {np.percentile(d, 95):.2f}, max {d.max():.2f} ms")
else:
    print("commits and AI7 edges differ:", c.size, M.size)
