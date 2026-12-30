# ISO-Flex output check, 2026-12-30

Does the ISO-Flex give one correct pulse per AO0 trigger, and which dial setting gives 1 V?

Setup: AO0 -> ISO-Flex input (and AI7 where noted); ISO-Flex output -> AI0, voltage mode, +;
AI1 grounded; no electrode or tissue. 100 kHz per channel. AO0 set to 5 V except in the sweep.
Pulses came from `scripts/fire.py` and `sweep.py`, except the app run below. `measure.py` analyses `fire.py` files.
Raw files stay local (gitignored).

| File | Range, dial (as reported) | Pulses | Trigger at AO0 | Output |
|---|---|---|---|---|
| `isoflex_single` | x1, near zero | 1 x 0.1 ms | 4.18 V | about 0.03 V |
| `isoflex_sweep_1ms` | x1, near zero | 2 x 1 ms (5.00, 5.25 V set) | 4.17 V both | 0.040 V both |
| `isoflex_x0.1_2turns_1ms` | x0.1, 2.00 turns | 1 x 1 ms | 4.17 V | 1.714 V |
| `isoflex_x0.1_1turn17_single_ai7unplugged` | x0.1, 1.17 turns | 1 x 0.1 ms | not recorded (AI7 unplugged) | peak 0.92 V |
| `isoflex_x0.1_1turn17_single` | x0.1, 1.17 turns | 1 x 0.1 ms | 4.18 V | 0.912 V |
| `isoflex_x0.1_1turn17_100pulses` | x0.1, 1.17 turns | 100 x 0.1 ms, 4/s | 4.18 V | 0.912 V (0.908-0.917) |
| `isoflex_x0.1_1turn17_ai7check` | x0.1, 1.17 turns | 5 x 0.1 ms | 4.18 V on AI7 | 0.912 V |
| `isoflex_x0.1_1turn26_single` | x0.1, 1.26 turns | 1 x 0.1 ms | 4.17 V | 0.998 V |

- 100 triggers gave 100 outputs, none missing or extra. Width at half height 90-100 us; the output
  crosses half height within 10 us of the trigger (one sample).
- The ISO-Flex input pulls AO0 from 5 V to 4.2 V, and setting 5.25 V did not raise it. The
  leaflet specifies 5-10 V. It triggered every time here, but outside its specification.
- Dial: a line through the two x0.1 points gives 0.97 V per turn, so 1 V is about 1.26 turns; one pulse there measured 0.998 V.

## The app driving the ISO-Flex

`scripts/app_run.py` (PID held at its 2 Hz limit, 50 s, app defaults, 5 V, dial 1.26; uses the dry run's
`rig_run.py`, saved on the laptop as `dry_rig_run.py`), checked with `scripts/check_app.py`.

- Intended / fired / AI7 / ISO-Flex output on AI0: 100 / 100 / 100 / 100. Every output within 0.1 ms of its
  AI7 pulse, none extra. No gaps, faults or safety trips.
- Newest sample -> AI7: median 17.08, p95 18.85, max 19.30 ms (dry run without the ISO-Flex: 15.90 / 16.86 / 17.10).
  114 late blocks of 6343, max 30.3 ms. Cause of the ~1 ms difference not investigated.
- Peak on AI0 1.053 V (1.046-1.062) at 20 kHz in the app, against 0.998 V at 100 kHz in the single pulse.
  Not explained; the two recordings scan the channels in a different order.

## Run from the app's own page

`20261230_115919_isoflex_test`: Rule on grounded AI1, 1 ms pulses, 31 s. 24 requested, 24 on AI7 and 24 out
of the ISO-Flex at 1.05 V. Newest sample -> AI7: median 16.65, max 18.90 ms. Plot: `scripts/plot_app.py`.

## Clock times saved in the recording

`scripts/clock_run.py` (as the PID run, 30 s), with the version that saves the host clock per pulse in
`events/action_stages`; checked with `scripts/check_clock.py`.

- 60 of 60 pulses came out, and all six times of each are identical to the run log's. The log holds one more
  pulse, fired outside the recording.
- Newest sample -> AI7: median 16.98, p95 19.15, max 19.35 ms, as before the change.
- Block received -> pulse submitted (just after the decision): about 3.8 ms; submitted -> board command: about 0.5 ms.

Not covered: a realistic load, long runs, current mode.
