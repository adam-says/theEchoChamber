"""Build the signal-generator test waveform: 8.192 s of real 4-AP CA3 LFP at 2 kHz.

Source: sample/test_AI0_AI1.h5, input AI0 (amplifier output volts), from 126.6 s.
That stretch holds four discharges (100-250 Hz envelope z > 10, peak z 47) and has
quiet ends, so it loops cleanly. Output, next to this script:

  lfp_ca3_4ap_2khz_16384.bin        int16 little-endian, +-32767 = +-AMPL/2 around OFST
  lfp_ca3_4ap_2khz_16384_volts.npy  the same waveform in volts (what AI0 should read back)
  LFPCA3.CSV                        Siglent EasyWave CSV for loading from a USB stick
  waveform.json                     provenance and the generator settings to use

Run from the repository root:  python docs/validation/siggen-lfp-20261201/make_waveform.py
"""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import decimate

OUT = Path(__file__).resolve().parent
SOURCE = "sample/test_AI0_AI1.h5"
FS, START_S, POINTS, DECIMATE = 20000, 126.6, 16384, 10   # 16384 points = SDG800 arb memory
PLAYBACK_HZ = FS // DECIMATE
CROSSFADE_S = 0.05

x = h5py.File(SOURCE, "r")["signals/ai_raw_V"][0].astype(np.float64)
s = int(START_S * FS)
# One second of margin on each side keeps the anti-alias filter's edges out of the loop.
wide = decimate(x[s - FS: s + POINTS * DECIMATE + FS], DECIMATE, ftype="fir", zero_phase=True)
seg = wide[PLAYBACK_HZ: PLAYBACK_HZ + POINTS]
seg = seg - np.median(seg)
k = int(CROSSFADE_S * PLAYBACK_HZ)
seg[-k:] = seg[-k:] * np.linspace(1, 0, k) + seg[0] * np.linspace(0, 1, k)  # end ramps into the first point

vmin, vmax = float(seg.min()), float(seg.max())
vpp, ofst = vmax - vmin, (vmax + vmin) / 2
codes = np.round((seg - ofst) / (vpp / 2) * 32767).astype("<i2")
assert codes.size == POINTS and abs(int(codes.max())) <= 32767 and abs(int(codes.min())) <= 32767

codes.tofile(OUT / "lfp_ca3_4ap_2khz_16384.bin")
np.save(OUT / "lfp_ca3_4ap_2khz_16384_volts.npy", seg)
# Front-panel USB recall: Siglent EasyWave CSV layout (5 header rows, 7 "," rows,
# "xpos,value", data from row 14; seconds and volts; CRLF). Short English name for the SDG.
header = [f"data length,{POINTS}", f"frequency,{PLAYBACK_HZ / POINTS}", f"amp,{vpp:.6f}",
          f"offset,{ofst:.6f}", "phase,0"] + [","] * 7 + ["xpos,value"]
rows = [f"{i / PLAYBACK_HZ:.6E},{v:.9f}" for i, v in enumerate(seg)]
(OUT / "LFPCA3.CSV").write_bytes(("\r\n".join(header + rows) + "\r\n").encode("ascii"))
meta = {
    "source": f"{SOURCE} signals/ai_raw_V channel 0 (AI0), whole-slice 4-AP recording",
    "source_start_s": START_S, "source_rate_hz": FS, "decimation": DECIMATE,
    "playback_rate_hz": PLAYBACK_HZ, "points": POINTS, "loop_s": POINTS / PLAYBACK_HZ,
    "dc_removed": "median of the window", "crossfade_ms": CROSSFADE_S * 1000,
    "range_V": [round(vmin, 6), round(vmax, 6)],
    "generator": {"FREQ_Hz": PLAYBACK_HZ / POINTS, "AMPL_Vpp": round(vpp, 5),
                  "OFST_V": round(ofst, 6), "load": "HighZ"},
    "data_encoding": "int16 little-endian; +-32767 maps to +-AMPL/2 around OFST "
                     "(confirm by reading back with WVDT? M50)",
}
(OUT / "waveform.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta["generator"]), f"range {vmin * 1e3:.2f} to {vmax * 1e3:.2f} mV")
