"""Input-only capture of AI0 (no AO task is created). Usage: python ai0_capture.py <seconds> <out.npy>"""
import sys, numpy as np, nidaqmx
from nidaqmx.constants import AcquisitionType, TerminalConfiguration
SEC, OUT, FS = float(sys.argv[1]), sys.argv[2], 20000
n = int(SEC * FS)
with nidaqmx.Task() as t:
    t.ai_channels.add_ai_voltage_chan("Dev2/ai0", terminal_config=TerminalConfiguration.RSE, min_val=-1, max_val=1)
    t.timing.cfg_samp_clk_timing(FS, sample_mode=AcquisitionType.FINITE, samps_per_chan=n)
    x = np.asarray(t.read(number_of_samples_per_channel=n, timeout=SEC + 10), dtype=np.float32)
np.save(OUT, x)
print(f"{n} samples, min {x.min()*1e3:.2f} mV, max {x.max()*1e3:.2f} mV, median {np.median(x)*1e3:.2f} mV, std {x.std()*1e3:.2f} mV")
