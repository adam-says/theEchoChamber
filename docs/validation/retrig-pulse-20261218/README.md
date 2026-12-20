# Retriggered AO pulse vs per-pulse start, 2026-12-18

Can a pulse with an exact, short width (the ISO-Flex takes its stimulation
duration from the trigger width; lab protocols use 0.1-0.2 ms) be fired faster
than by starting a finite AO task for every pulse? Dry bench, isolator disconnected.

## Setup

| Item | Value |
|---|---|
| DAQ | NI USB-6343 `Dev2`, Windows laptop (rebooted since 2026-12-01), NI-DAQmx Python 1.6 |
| Wiring | AO0 -> AI1 and AI7 only; no extra wire for the trigger |
| Tool | `tools/ni_pulse_latency.py --device Dev2 --methods finite retrig --pulses 200 --width-ms <w>` |
| Rate | AO and AI at 20 kHz (pulse widths in 50 us steps) |
| Level | 1 V, active high, 200 ms between pulses |

Methods:
- `finite` (what the app does now): preloaded finite AO pulse, `start()` per pulse.
- `retrig`: the same preloaded pulse, started once with a retriggerable digital-edge
  start trigger on PFI0; each pulse is fired by one on-demand digital write to
  `port1/line0`, which is the same physical pin as PFI0. The board accepted
  writing and triggering on the same pin, so no wire was needed.

## Results (round trip = newest AI sample in host memory -> pulse edge on AI7)

| Method | Width | Round trip median / p95 / max | Firing call median / p95 | Measured width |
|---|---|---|---|---|
| finite | 0.1 ms | 21.80 / 32.10 / 63.15 ms | 12.56 / 23.02 ms | 0.10 ms |
| retrig | 0.1 ms | **16.30 / 17.00 / 29.60 ms** | 7.44 / 7.89 ms | 0.10 ms |
| retrig | 0.2 ms | 16.00 / 16.73 / 54.55 ms | 7.22 / 7.81 ms | 0.20 ms |
| finite | 5 ms | 21.80 / 32.40 / 51.55 ms | 12.30 / 22.93 ms | 5.00 ms |
| retrig | 5 ms | 16.30 / 17.00 / 18.70 ms | 7.24 / 7.58 ms | 5.00 ms |

- Retriggering keeps the width exact and saves ~5.5 ms at the median and ~15 ms at p95: the per-pulse `start()` call is slow and erratic, one digital write is ~7.4 ms and steady.
- `finite` was faster today (21.8 ms median) than on 2026-12-01 (32.1 ms, `../ao-latency-20261201/`), with the same code; the laptop had restarted in between. Pulse width does not change it (0.1 vs 5 ms identical). Compare methods within one session only.
- Each run had one of 200 pulses not paired to an edge (199 seen); not investigated.
- The digital write is slower than an on-demand AO write (4.6 ms on 2026-12-01).


## In the app (`FinitePulseAo` switched to the retriggered pulse)

Same session, same input (RSDG805 playing the LFP loop on AI0), Rule controller on its
defaults, 10 ms blocks, 1 V 5 ms trigger, 120 s each, driven by
`../controller-keepup-20261202/scripts/rig_run.py`. First the committed app
(`echoChamber.py` at `9df2ddb`, start per pulse), then the same file with the switch.

| Measure (median / p95 / max, ms) | Start per pulse | Retriggered |
|---|---|---|
| Newest sample seen -> pulse on AI7 | 24.35 / 36.25 / 48.75 | **16.55 / 29.89 / 39.65** |
| Decision sample -> pulse on AI7 | 29.58 / 40.63 / 50.80 | 22.40 / 33.91 / 43.00 |
| Host: firing call (start, or both trigger writes) | 18.48 / 25.39 / 31.68 | 17.64 / 21.08 / 24.68 |
| Pulses committed / cancelled as "busy" | 126 / 94 | 179 / 107 |
| Late blocks / max block | 192 of 13378 / 34.1 ms | 255 of 13392 / 35.3 ms |

- The app gains ~8 ms at the median and ~6 ms at p95 (newest sample -> pulse); no faults.
- The logged "NI start" stamps now span both trigger writes (high, then low); the pulse
  begins during the first, so that call is longer than the delay it causes.
- Both runs cancelled many Rule requests because the single worker was still busy with
  the previous pulse (~23 ms per pulse either way). Not caused by the switch.
- The "busy" cancellations come from the input, not the firing: AI0 had no
  generator signal this session (flat at -26 mV, most likely the generator output off
  or unplugged, leaving AI0 floating) and showed a full-size copy of every output
  pulse 3 samples after AI7, i.e. multiplexer ghosting from the channel scanned just
  before it. Rule reacted to its own pulses, asking again 18-40 ms later while the
  worker was still busy. On 2026-12-02, with the generator playing, there were none.
  With `stimulation_recovery_ms` at its default 0, a real stimulus artefact on the
  recording electrode could drive the same loop.
- `ao_command_V` contains the cancelled pulses too (286 command pulses, 179 fired in the
  retriggered run): the command trace is not a record of what went out. Use AI7.

## PID and ESN in the app (retriggered), same session

Same input as above (floating AI0 with ghosted output pulses), 120 s each. PID:
kp 1, target z 2, max 2 Hz. ESN: defaults. Valid for output timing only.

| Measure (median / p95 / max, ms) | PID | ESN |
|---|---|---|
| Pulses committed / cancelled | 75 / 0 | 9 / 0 |
| Newest sample seen -> pulse on AI7 | 16.15 / 17.42 / 41.85 | see note |
| Decision sample -> pulse on AI7 | 26.10 / 27.37 / 51.80 | see note |
| Late blocks / max block | 139 of 13394 / 49.9 ms | 190 of 12221 / 53.2 ms |

ESN fired 9 pulses (newest sample -> edge 10.4-22.6 ms, read directly from AI7).
`tools/ao_latency.py` missed them at first: it took the pulse level from the 99.9th
percentile, below which 9 short pulses vanish. It now uses the maximum; all
analyses in `docs/validation/` were regenerated (pulse-timing numbers unchanged;
"input edge" lines on LFP inputs changed and remain not meaningful there).

## Intended vs fired output in recordings

Recordings now hold three output traces:
- `signals/ao_command_V`: **intended**, every pulse a controller requested, at its decision sample, including cancelled ones (unchanged, now described as such in its attributes).
- `signals/ao_fired_V` (new): only the pulses the board was told to fire (`ao_commit`), at the same samples as the intended trace.
- `signals/actual_stim_monitor_V`: the physical output on AI7.

Check run `20261218_140949_..._fired_trace_rule_10ms` (Rule, 60 s, same floating AI0):
56 intended, 34 fired, 34 edges on AI7; every fired pulse is in the intended trace and
matches an AI7 edge 21.6 ms median later (p95 34.8, max 43.0).
