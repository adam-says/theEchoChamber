"""Input only: how stale is AI data when a read returns, for different read styles."""
import time, numpy as np, nidaqmx
from nidaqmx.constants import AcquisitionType, TerminalConfiguration
from nidaqmx.stream_readers import AnalogSingleChannelReader
RATE = 20000
def run(mode, chunk):
    with nidaqmx.Task("arrival") as ai:
        ai.ai_channels.add_ai_voltage_chan("Dev2/ai7", min_val=-10, max_val=10, terminal_config=TerminalConfiguration.RSE)
        ai.timing.cfg_samp_clk_timing(RATE, sample_mode=AcquisitionType.CONTINUOUS, samps_per_chan=RATE * 10)
        r = AnalogSingleChannelReader(ai.in_stream); buf = np.empty(RATE)
        ai.start(); t0 = time.perf_counter(); got = 0; ts, ns = [], []
        while time.perf_counter() - t0 < 4.0:
            if mode == "poll":
                n = ai.in_stream.avail_samp_per_chan
                if not n:
                    continue
            else:
                n = chunk
            got += r.read_many_sample(buf[:n], number_of_samples_per_channel=n, timeout=2.0)
            ts.append(time.perf_counter() - t0); ns.append(got)
        ts, ns = np.array(ts[20:]), np.array(ns[20:])
        lag = ts * 1000 - ns * 1000 / RATE      # host time minus newest-sample time, plus an unknown constant
        rel = lag - lag.min()                   # extra staleness above the freshest read seen
        sizes = np.diff(ns)
        print(f"{mode:>5} {chunk or '':>4}: reads {ns.size:5d}, samples per read median {np.median(sizes):6.0f}, "
              f"extra staleness median {np.median(rel):5.2f}  p95 {np.percentile(rel,95):5.2f}  max {rel.max():5.2f} ms")
run("poll", None); run("block", 100); run("block", 200)
