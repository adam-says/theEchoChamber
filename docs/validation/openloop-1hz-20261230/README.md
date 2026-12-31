# Open-loop 1 Hz stimulation, 2026-12-30

Recording `20261230_162848_open1hz.h5` (25.0 min, no gaps; kept locally, not in git).
Periodic controller, 1 Hz, 1 ms, 0.3 mA (current reported by the experimenter). 932 pulses from
0.1 to 931.1 s, none missing. Artifact sign: negative to 175 s, positive 176-248 s, negative after.
Electrodes: stimulation in CA1 stratum radiatum at the border with the subiculum; recording (AI0) in
the deep layers of the entorhinal cortex.

Events are discharges above 0.08 mV (1-80 Hz, artifact samples interpolated).

| Event onset (s) | Stimulation | Duration (s) | Onset to onset (s) | Discharges/s, first min |
|---|---|---|---|---|
| 58.9 | on | 98 | | 2.4 |
| 332.1 | on | 105 | 273 | 2.7 |
| 594.1 | on | 113 (92 up to a recording disturbance at 686-696 s) | 262 | 3.1 |
| 849.0 | on, stopped 82 s into the event | 104 | 255 | 3.0 |
| 1105.8 | off | 71 | 257 | 3.4 |
| 1376.0 | off | 71 | 270 | 2.8 |

- Duration, 4 on vs 2 off: exact rank test p = 0.13, the smallest two-sided value this sample
  size allows. At a 0.12 mV threshold the groups overlap (on 68, 59, 111, 98; off 59, 44).
- Discharge within 100 ms after a pulse: 39, 41, 50, 46 % of pulses in the four stimulated events,
  against 21-24 % at matching times without pulses. Discharge phase vs pulse: p < 0.001
  (2000 shifts of whole events); without stimulation p = 0.10.
- Between events: 10 of 513 pulses followed by a discharge within 100 ms, so neither residual
  artifact nor the pulse alone explains the effect.
- The earlier no-stimulation baseline (15:17) had onsets 304-358 s apart, but it was recorded over
  an hour before and the slice had been stimulated in between; it is not a matched control.
- One slice, one on-off sequence. No event fell in the reversed-polarity part.
