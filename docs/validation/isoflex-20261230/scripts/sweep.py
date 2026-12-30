"""One trigger pulse per level, rising, until the loaded trigger holds 5 V. Same channels and scan order as fire.py.

Usage: python sweep.py <out.npz> <width ms>
Stops early if the ISO-Flex output on AI0 passes 5 V (AI0 reads to 10 V) or the trigger stops rising (AO0 current limit).
"""
import sys, time
import numpy as np
import nidaqmx
from nidaqmx.constants import AcquisitionType, TerminalConfiguration

OUT, WIDTH_MS, FS = sys.argv[1], float(sys.argv[2]), 100_000
if not 0 < WIDTH_MS <= 1:
    raise SystemExit("width must be at most 1 ms")
w = round(WIDTH_MS * FS / 1000); n = int(0.2 * FS)
kept, previous = {}, 0.0
try:
    for level in np.arange(5.0, 8.01, 0.25):   # ISO-Flex input is rated 5-10 V
        with nidaqmx.Task() as ai, nidaqmx.Task() as ao:
            for ch in ("ai7", "ai1", "ai0"):
                ai.ai_channels.add_ai_voltage_chan(f"Dev2/{ch}", terminal_config=TerminalConfiguration.RSE, min_val=-10, max_val=10)
            ai.timing.cfg_samp_clk_timing(FS, sample_mode=AcquisitionType.FINITE, samps_per_chan=n)
            ao.ao_channels.add_ao_voltage_chan("Dev2/ao0", min_val=-10, max_val=10)
            ao.timing.cfg_samp_clk_timing(FS, sample_mode=AcquisitionType.FINITE, samps_per_chan=w + 1)
            ao.write(np.append(np.full(w, level), 0.0), auto_start=False)
            ai.start(); time.sleep(0.05); ao.start(); ao.wait_until_done(timeout=2)
            x = np.asarray(ai.read(number_of_samples_per_channel=n, timeout=5))
        kept[f"level_{level:.2f}"] = x.astype(np.float32)
        up = np.flatnonzero((x[0][1:] > 1) & (x[0][:-1] <= 1))
        if not up.size:
            print(f"{level:.2f} V: no trigger seen on AI7, stopping"); break
        i = up[0] + 1; q = w // 4
        trig = x[0][i + q:i + w - 1].mean(); out = x[2][i + q:i + w - 1].mean() - np.median(x[2]); peak = np.abs(x[2]).max()
        print(f"set {level:.2f} V: trigger {trig:.3f} V, output {out:.4f} V (largest |AI0| {peak:.3f} V)", flush=True)
        if peak > 5: print("output above 5 V, stopping"); break
        if trig >= 5.0: print("trigger holds 5 V, stopping"); break
        if trig - previous < 0.03: print("trigger no longer rises, stopping"); break
        previous = trig; time.sleep(0.3)
finally:
    with nidaqmx.Task() as z:
        z.ao_channels.add_ao_voltage_chan("Dev2/ao0", min_val=-10, max_val=10); z.write(0.0)
np.savez_compressed(OUT, fs=FS, width_ms=WIDTH_MS, **kept)
