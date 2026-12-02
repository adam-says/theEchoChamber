# Signal-generator LFP test input, 2026-12-01/02

A repeatable, realistic AI0 input for the controller keep-up tests (Rule, PID, ESN):
8.192 s of 4-AP CA3 LFP looped by the RS PRO RSDG805 (Siglent SDG800) signal generator.

## Waveform

`make_waveform.py` builds it from `sample/test_AI0_AI1.h5` (AI0, from 126.6 s,
decimated 20 -> 2 kHz, 16,384 points = the generator's arb memory). Outputs and
generator settings are in `waveform.json`; `waveform.png` compares source and loop.
The canonical CA3 slow-wave recordings were not available on either machine, so this
is the 4-AP sample; its discharges are sharp and shrink from ~-160 to ~-45 mV at 2 kHz.

Loaded from a USB stick as `LFPCA3.CSV` (EasyWave CSV). Generator: load HighZ,
0.1220703 Hz, 73 mVpp, offset -8.7 mV.

## Check on the rig, 2026-12-02

`scripts/ai0_capture.py`: 20 s of AI0 only (no AO task), Dev2, RSE, +-1 V range, 20 kHz.
Raw: `raw/20261202_ai0_lfpca3_capture_20s_20kHz.npy` (local only, gitignored).
Plot: `ai0_capture_check.png`.

| Measure | Value |
|---|---|
| Loop period on AI0 | 8.1915 s (expected 8.192), loop-to-loop r = 0.979 |
| Range on AI0 | -51.2 to +26.6 mV (waveform -45.2 to +27.8) |
| Match to the waveform (2 kHz, circular alignment) | r = 0.80 (0.95 first loop); gain 0.79; offset -3.9 mV |
| Residual after fit | 1.18 mV rms vs 1.96 mV signal std |

The generator plays the intended waveform with the intended period. AI0 is noisier
than the waveform (about 1 mV rms extra) and sits ~4 mV low; at 73 mVpp the
generator's own noise floor is a large share of the signal. Adequate as a
processing-load input; not a precise reproduction of the recording.
