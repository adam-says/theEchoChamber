# Controller keep-up on the rig, 2026-12-02

Do Rule, PID and ESN keep up with 10 ms blocks and the polling AI reader, on real
hardware with a realistic input? Dry bench: no isolator, electrode or tissue.

## Setup

| Item | Value |
|---|---|
| DAQ | NI USB-6343 `Dev2`, Windows laptop, Python 3.9.1, NI-DAQmx Python 1.6 |
| AI0 | RSDG805 playing the 8.192 s 4-AP CA3 LFP loop (`../siggen-lfp-20261201/`) |
| AI1, AI7 | AO0 loopback only; AI7 recorded as `actual_stim_monitor_V` |
| Sampling, blocks | 20 kHz RSE, 10 ms processing blocks (200 samples) |
| Code | Branch `refactor/simple-multicontroller` at `c7c43c6` (polling AI reader) |
| Trigger | 1 V, 5 ms, active high, 10 ms minimum interval |
| Run | `scripts/run_all.py` -> `scripts/rig_run.py`: start, wait for calibration (~11 s), arm, record 180 s |

Controller settings: Rule and ESN on their defaults (Rule z 1.5-3.0, 100-250 Hz;
ESN `esn_corrected_v1`, 3 SD over 10 s). PID: kp 1, ki 0, kd 0, target z 2,
max 2 Hz, 5 ms updates, 100-250 Hz. The first PID run (`103849`) had its settings
rejected (the command needs every parameter), so it ran with zero gains and fired
nothing; it is kept as a no-output reference.

## Results

| Run | Pulses out | Late blocks (> 10 ms) | Max block | Gaps | Faults / safety trips |
|---|---|---|---|---|---|
| Rule `103511` | 88 | 159 of 19380 (0.8 %) | 32.1 ms | 0 | none / 0 |
| PID, zero gains `103849` | 0 | 64 of 19414 (0.3 %) | 19.2 ms | 0 | none / 0 |
| ESN `104218` | 81 | 256 of 18205 (1.4 %) | 37.9 ms | 0 | none / 0 |
| PID `104600` | 70 | 150 of 19418 (0.8 %) | 52.8 ms | 0 | none / 0 |

Delays per pulse (median / p95 / max, ms). The first two rows are on the AI clock:

| Measure | Rule | ESN | PID |
|---|---|---|---|
| Newest sample seen -> pulse on AI7 | 23.05 / 30.19 / 32.85 | 23.80 / 33.10 / 34.10 | 22.40 / 29.62 / 30.70 |
| Decision sample -> pulse on AI7 | 27.93 / 37.18 / 41.70 | 28.45 / 39.20 / 42.50 | 32.35 / 39.57 / 40.65 |
| Host: AI read -> processing start | 0.17 / 0.29 / 0.37 | 0.17 / 0.27 / 0.69 | 0.17 / 0.26 / 0.36 |
| Host: processing -> pulse submitted | 3.19 / 6.71 / 7.47 | 4.71 / 7.95 / 9.15 | 3.08 / 6.44 / 6.71 |
| Host: NI `start()` call | 18.65 / 26.39 / 29.57 | 17.65 / 25.35 / 30.50 | 18.59 / 26.71 / 31.15 |

- All three keep up. There are no sample gaps and no faults, and at every pulse the block began processing within 0.7 ms of its AI read, so no backlog built up.
- About 1 % of blocks take longer than 10 ms. This happens even with no output (the zero-gain PID run), so pulse firing is not the only cause. ESN has the most.
- The occasional slow block does not accumulate: the processing thread catches up, so there are no gaps and no queue lag at pulse times. For comparison, the last block before shutdown took 1.2-3.3 ms.
- With every controller, the NI `start()` call still accounts for most of the delay, about 18 ms of the ~23 ms from the newest sample to the pulse.
- Decision -> pulse is longer for PID because its pulses come from a rate schedule rather than straight from a threshold crossing.
- "Input edge" lines in `analysis/` do not apply here: the LFP has no clean input edges.

Not measured: the full per-block time distribution, because only the count of late blocks and the maximum are recorded. The cause of the late blocks has not been investigated.

`raw/` (local only, gitignored) holds the four `.h5` recordings and their run logs.
Regenerate the analysis with `python tools/ao_latency.py raw/<file>.h5`.
