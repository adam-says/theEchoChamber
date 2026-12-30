"""Fire a fixed number of AO0 trigger pulses and record AI7 (trigger), AI1 (grounded), AI0 (ISO-Flex output).

Usage: python fire.py <out.npz> [--pulses 1] [--level 5] [--width-ms 0.1] [--interval 0.5]
Scan order puts grounded AI1 between AI7 and AI0, so AI0 cannot pick up the trigger's leftover charge.
"""
import argparse, time
import numpy as np
import nidaqmx
from nidaqmx.constants import AcquisitionType, TerminalConfiguration

p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("--pulses", type=int, default=1)
p.add_argument("--level", type=float, default=5.0); p.add_argument("--width-ms", type=float, default=0.1)
p.add_argument("--interval", type=float, default=0.5)
p.add_argument("--trigger-channel", default="ai7", help="_ao0_vs_aognd reads AO0 inside the board, no wire needed")
a = p.parse_args()
if not (0 < a.level <= 5 and 0 < a.width_ms <= 1 and 1 <= a.pulses <= 200 and a.interval >= 0.1):
    raise SystemExit("outside the allowed test limits")
FS = 100_000
n = int((0.4 + a.pulses * a.interval) * FS)
wave = np.append(np.full(max(1, round(a.width_ms * FS / 1000)), a.level), 0.0)
try:
    with nidaqmx.Task() as ai, nidaqmx.Task() as ao:
        for ch in (a.trigger_channel, "ai1", "ai0"):
            config = {} if ch.startswith("_") else {"terminal_config": TerminalConfiguration.RSE}
            ai.ai_channels.add_ai_voltage_chan(f"Dev2/{ch}", min_val=-10, max_val=10, **config)
        ai.timing.cfg_samp_clk_timing(FS, sample_mode=AcquisitionType.FINITE, samps_per_chan=n)
        ao.ao_channels.add_ao_voltage_chan("Dev2/ao0", min_val=-10, max_val=10)
        ao.timing.cfg_samp_clk_timing(FS, sample_mode=AcquisitionType.FINITE, samps_per_chan=wave.size)
        ao.write(wave, auto_start=False)
        ai.start(); time.sleep(0.2)
        for _ in range(a.pulses):
            t = time.perf_counter()
            ao.start(); ao.wait_until_done(timeout=2); ao.stop()
            time.sleep(max(0, a.interval - 0.05 - (time.perf_counter() - t)))
        x = np.asarray(ai.read(number_of_samples_per_channel=n, timeout=n / FS + 5), dtype=np.float32)
finally:
    with nidaqmx.Task() as z:
        z.ao_channels.add_ao_voltage_chan("Dev2/ao0", min_val=-10, max_val=10); z.write(0.0)
np.savez_compressed(a.out, fs=FS, level=a.level, width_ms=a.width_ms, pulses=a.pulses, trigger_channel=a.trigger_channel, trigger=x[0], ai1=x[1], ai0=x[2])
print("saved", a.out)
