"""Compare the clock times saved per pulse in the recording with the run log. Usage: python check_clock.py <file.h5> <run.log>"""
import re, sys
from datetime import datetime
import h5py
import numpy as np
K = ("ai_received_ns", "processing_started_ns", "submitted_ns", "worker_picked_ns", "ni_start_begin_ns", "ni_start_end_ns")
with h5py.File(sys.argv[1]) as f:
    d = f["events/action_stages"]; off = int(d.attrs["clock_ns_to_unix_ns"]); s = d[:]
    fs = float(f.attrs["sample_rate_hz"]); first = int(f.attrs["first_ai_sample_index"]); m = f["signals/actual_stim_monitor_V"][0]
s = s[s["stage"] == b"ao_commit"]
log = {}
for l in open(sys.argv[2]):
    if "AO timing pulse=" in l:
        log[re.search(r"pulse=(\S+)", l)[1]] = [int(v) if v != "None" else 0 for v in (re.search(k + r"=(\w+)", l)[1] for k in K)]
same = sum(log.get(r["request_id"].decode()) == [int(r[k]) for k in K] for r in s)
print(f"{s.size} fired pulses in the recording, {len(log)} in the log, {same} with all six times identical")
print("first pulse decided at", datetime.fromtimestamp((int(s[0]["submitted_ns"]) + off) / 1e9).isoformat(sep=" "))
for a, b in zip(K, K[1:]):
    d = (s[b] - s[a]) / 1e6; print(f"  {a[:-3]} -> {b[:-3]}: median {np.median(d):.2f}, max {d.max():.2f} ms")
