# Dry run before the first experiment, 2026-12-30

Does the app, on its own defaults, put out the lab's real trigger pulse (0.1 ms)
reliably with each controller? No isolator, amplifier or tissue in the loop.

Setup: USB-6343 `Dev2`; AO0 -> AI1 and AI7; AI0 shorted to ground; 20 kHz, 10 ms blocks.
Code: `edbcd94` plus the 0.1 ms default (`config/defaults.json`). Level set to 5 V.
The app ran without `--stim-monitor-ai`, so AI7 came from the new default.
Scripts: `scripts/run_all.py` -> `rig_run.py`; checks: `scripts/check.py raw`, `scripts/crosstalk.py raw`.

| | PID, 50 s | Rule, 30 s | ESN, 30 s |
|---|---|---|---|
| Intended / fired / seen on AI7 / on AI1 | 100 / 100 / 100 / 100 | 41 / 41 / 41 / 41 | 12 / 12 / 12 / 12 |
| Newest sample -> AI7, median / p95 / max (ms) | 15.90 / 16.86 / 17.10 | 15.70 / 17.05 / 17.10 | 16.03 / 17.00 / 17.05 |
| Controller's decision sample -> AI7, median / p95 / max (ms) | 25.85 / 26.80 / 27.05 | 20.55 / 24.95 / 26.90 | 24.30 / 26.03 / 26.50 |
| Late blocks / max block | 115 of 6327 / 25.1 ms | 49 of 4323 / 24.7 ms | 57 of 3170 / 25.0 ms |

No gaps, faults or safety trips. PID used target z -5 to hold it at its 2 Hz limit; Rule and ESN used defaults.

- Width: every pulse is above half height for 2 samples (0.1 ms) and reaches 5.00 V. In 5 pulses the
  edges fell between samples (e.g. 1.70, 5.00, 3.31 V), which spreads 0.1 ms over 3 samples.
- AI0: no ghosting of the pulse with the input grounded (the mean around pulses is flat). A few single
  samples at a pulse edge deviate by up to 3.0 mV, against 1.6 mV elsewhere. The z-score after a pulse
  is unaffected and Rule did not retrigger itself.
- Rule fired 1.4 times/s and ESN 0.4 times/s on a grounded input: thresholds are relative to
  the baseline, so noise alone crosses them.

Not covered: the ISO-Flex, the amplifier, stimulation artefacts, long runs.
