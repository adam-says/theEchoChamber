# AO pulse latency on the NI USB-6343, 2026-12-01

Dry bench measurements of how long the system takes from an input event to a
trigger pulse physically on AO0, and which parts of that delay can be removed.
No isolator, electrode, or tissue was connected.

## Setup

| Item | Value |
|---|---|
| DAQ | NI USB-6343 (`Dev2`, serial 36189644), Windows laptop, NI-DAQmx Python 1.6, Python 3.9.1 |
| AI0 | Signal generator: square pulses, 10 Hz, 15 ms wide, -0.5 to +0.5 V (runs from 15:23 on) |
| AI1, AI7 | Both wired only to AO0 (loopback). AI7 is recorded as `actual_stim_monitor_V` (`--stim-monitor-ai ai7`) |
| AO0 | Wired only to AI1 and AI7 |
| Sampling | 20 kHz, RSE |
| Controller | Test: threshold 0 mV, minimum duration 1 ms (10 ms in the 14:19 run) |
| Trigger | 1 V, 5 ms, active high, 10 ms minimum onset-to-onset interval |
| Code | Branch `refactor/simple-multicontroller` at `932d6c1`; the 15:24+ runs add the polling AI reader described below |

Every delay below is measured on the AI sample clock (edge positions in the
recorded signals), so host timer jitter does not enter it. "Generator edge -> pulse"
is the full closed-loop delay: rising edge on AI0 to rising edge of the output on AI7.

## 1. Where the delay went (app as committed, blocking AI reads)

`20261201_152310_baseline_blockingread_10ms`, 60 s, 10 ms processing blocks:

| Measure | Median | p95 | Max |
|---|---|---|---|
| Generator edge -> pulse on AI7 | 42.35 ms | 50.56 ms | 65.15 ms |
| Recorded AO command -> pulse on AI7 | 41.40 ms | 49.61 ms | 64.20 ms |
| Host: AI read returned -> NI start call returned | 17.53 ms | 24.01 ms | 51.62 ms |
| Host: NI `task.start()` call alone | 13.26 ms | 19.19 ms | 45.28 ms |
| Host: processing -> pulse submitted | 2.87 ms | 5.31 ms | 12.66 ms |

604 of 605 generator pulses produced an output. Earlier runs the same day
(14:19, 14:26) gave 47-48 ms command -> pulse with the same code.

## 2. Firing method, isolated from the app (`tools/ni_pulse_latency.py`)

100 pulses per row. Round trip = newest AI sample in host memory at the moment of
firing -> pulse edge on AI7, with AI read by polling.

| Method | AI USB transfer size | Round trip median / p95 / max | Firing call median | Pulse width |
|---|---|---|---|---|
| Preloaded finite task, `start()` per pulse (app's method) | default | 32.10 / 33.10 / 33.40 ms | 17.65 ms | 5.00 ms exact |
| Preloaded finite task, `start()` per pulse | 2048 B | 32.40 / 33.10 / 63.50 ms | 17.70 ms | 5.00 ms exact |
| On-demand AO writes (high, sleep 5 ms, low) | default | 17.85 / 18.85 / 19.20 ms | 4.62 ms | 15.15 ms (15.1-16.5) |
| On-demand AO writes | 2048 B | 17.80 / 18.80 / 19.10 ms | 4.58 ms | 15.15 ms |
| On-demand AO writes | 1024 B (driver minimum) | 18.15 / 18.80 / 18.85 ms | 4.64 ms | 15.12 ms |

Findings: the NI finite-task start costs ~18 ms over USB; a single on-demand write
~4.6 ms. The AI USB transfer request size has no effect. On-demand pulses are
~15 ms wide because the closing write also takes ~5 ms. A DO-triggered variant
(arm the finite task ahead, fire with a digital write) was tried earlier by the
user and did not speed things up. Raw output: `analysis/pulse_methods_default_xfer.txt`.

## 3. How fresh AI data is when a read returns (`scripts/ai_arrival.py`, input only)

| Read style | Samples per read (median) | Extra staleness median / p95 / max |
|---|---|---|
| Poll `avail_samp_per_chan`, read whatever arrived | 14 | 0.15 / 0.25 / 6.65 ms |
| Blocking read of 100 samples (5 ms) | 100 | 10.01 / 17.20 / 19.01 ms |
| Blocking read of 200 samples (10 ms, app default) | 200 | 10.73 / 17.63 / 19.17 ms |

"Extra staleness" is host time minus sample time of the newest sample, relative to
the freshest read in that run; it shows how late a read returns after its data
arrived, not the absolute input latency. Data reaches host memory in ~0.7 ms
pieces when the program keeps reading. Without reads, `total_samp_per_chan_acquired`
only advanced in 16,384-sample steps (819 ms), so reading is what pulls data across.

## 4. The app with a polling AI reader, and shorter blocks

The reader waits until `avail_samp_per_chan >= chunk_size`, then reads (one CPU
core spins while waiting). Same generator, controller and trigger as section 1.

| Run | Block | Generator edge -> pulse median / p95 / max | Pulses out / in | Late blocks |
|---|---|---|---|---|
| `baseline_blockingread_10ms` | 10 ms, blocking read | 42.35 / 50.56 / 65.15 ms | 604 / 605 | 594 of 6165 |
| `pollread_10ms` | 10 ms | **28.10 / 35.89 / 41.55 ms** | 603 / 604 | 598 of 6182 |
| `pollread_5ms` | 5 ms | 26.90 / 34.19 / 50.90 ms | 603 / 604 | 771 of 12370 |
| `pollread_2ms` | 2 ms | not valid: processing fell behind | 556 / 580 | 5743 of 29799 |

- Polling removes ~14 ms from the median and ~15 ms from p95; the worst case drops from 65 to 42 ms.
- 5 ms blocks gain only ~1 ms more and raise the worst case.
- At 2 ms the processing thread could not keep up: AI read -> processing start grew to 114 ms median (250 ms max), so that run's latencies reflect a backlog, not the pipeline.
- With polling, the NI `start()` call itself got slower (13 -> 17-20 ms median), probably because the polling and the start share the USB driver.
- Late blocks at 10 ms roughly equal the number of pulses in both versions; not investigated yet.

## Other runs in `raw/`

- `20261201_141445_pulseTest`: generator faster than the 10 ms minimum interval (158 cancelled pulses), so input/output pairing is ambiguous; not used.
- `20261201_141949_echo`: user's run, Test controller with 10 ms minimum duration, AI7 monitor.
- `20261201_142641_testController_1msMinDur`: user's run, 1 ms minimum duration, AI1 loopback.

Per-file analysis output is in `analysis/` (regenerate with
`python tools/ao_latency.py raw/<file>.h5 [--monitor ai1]`). Each `.h5` names its
run log in its metadata; both are in `raw/`. `scripts/rig_run.py` drives a headless
run over the app's websocket exactly as used here.
