# Closed-loop check and tuning, 2026-12-30

Source: `20261230_160331_testClosedLoop.h5` (Rule), `20261230_160628_testClosedLoop.h5` (PID)
and the 23.8 min `20261230_151736_baseline.h5`. The recordings are kept locally in
`recordings/`, not in git. Trigger pulses were 1 ms, 5 V.

Stimulation amplitude (reported by the experimenter; set on the ISO-Flex, not saved in the
recordings): 0.2 mA at first, then 0.5 mA. The likely switch, inferred from the artifact
(the experimenter agrees: "I think so"): `20261230_155415_stimCalibration.h5`, between 213 and 290 s into the file, where
the artifact peak steps from about -14 to -23 mV. It stays at -23 to -25 mV in the three later
files, so both closed-loop runs were probably at 0.5 mA. The step is 1.6x, not the 2.5x of the
current, so the artifact size is not a calibrated measure of current.
The 1 ms width was chosen for these pilot experiments.
The later `openloop1hz` recording was at 0.3 mA, with the polarity changed during the recording.
Electrodes: stimulation in CA1 stratum radiatum at the border with the subiculum; recording (AI0) in
the deep layers of the entorhinal cortex.

## On the rig

| Run | Settings | Pulses sent | What happened |
|---|---|---|---|
| Rule, 27 s + 38 s | 3 SD / 1.5 SD | 38 | 30 of 64 requests came within 1 ms of a pulse edge (artifact); 26 requests were cancelled because the output was busy |
| PID, 53 s | Kp Ki Kd 1, target 0 | 107 | Held at its 2 Hz maximum |
| PID, 65 s | Kp 0.05, Ki Kd 0, target 0 | 10 | Low rate |

The artifact is about -24 mV and falls below 0.1 mV 1.7 ms after pulse onset (1 ms pulse).

## Baseline replay

Real controllers, calibrated at 200 s, with the measured artifact added after each pulse.
The recorded activity cannot respond to these pulses, so this measures detection, not effect.

| Controller | Artifact mask | Pulses | Per min in quiet periods | Delay after the 4 onsets (s) |
|---|---|---|---|---|
| Rule 3 SD | no | 5468 | 166 | 0.00, 0.00, 0.03, 0.11 |
| Rule 8 SD | yes | 1117 | 2.0 | 0.01, 0.00, 0.44, 1.50 |
| Rule 8 SD | no | 1338 | 2.0 | 0.01, 0.00, 0.44, 1.50 |
| PID 1/1/1, target 0 | no | 2445 | 101 | 0.23, 0.10, 0.35, 0.38 |
| PID 2/0/0, target 8 | yes or no | 740 | 1.7 | 0.00, 0.00, 0.44, 1.49 |

Short delays at 3 SD and for PID 1/1/1 are not detection: both pulse almost continuously.
Settings were chosen and tested on the same single slice.

## Closed-loop periodic pulsing

Baseline replay with the measured artifact, default settings, calibrated at 200 s.
Pulse trains at 1 Hz: 320.3-454.8, 678.3-833.3, 840.7-847.1, 1025.9-1325.7 and 1330.1-1413.3 s.
Event onsets (first discharge): 318.2, 677.4, 1023.7 and 1327.2 s, so pulsing starts 0.9-2.9 s later.
At 5 and 20 Hz the trains are the same, except that the first ends at 447.7 s.
Calibrated at 560 s, 20 Hz: 678.5-820.2, 1025.9-1255.7, 1330.1-1413.3 s.
The 25 ms wait after each masked artifact is where median z returned to its pre-pulse level.
Discharges were slightly more frequent 50-100 ms after a pulse (13 and 17 against about 6 and 9
per 50 ms bin), so pulses may sometimes evoke them; not tested statistically.

`scripts/` holds the analysis as run; paths point to a temporary folder. `analysis/tuning.png` is the plot.
