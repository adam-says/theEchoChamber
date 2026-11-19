# Writing an Echo Chamber controller

Controllers are algorithm puzzle pieces. They receive both calibrated input
channels and may request stimulation pulses. They never open DAQ tasks, select
physical channels, generate trigger voltages, or bypass the shared stimulation
safety layer.

Start from `controllers/template.py`. A controller implements three methods:

- `step(ControllerInput) -> StepResult`
- `reset(keep_calibration=False)`
- `drain()`

`ControllerInput.samples_mv` always has shape `(2, samples)`. Physical channel
identifiers and user-defined names are supplied separately in the input
metadata. A one-channel algorithm exposes an `analysis_channel` setting; an
algorithm that compares both channels can use both arrays directly.

The output is a `ControllerAction`. Pulse controllers return either absolute
`pulse_sample_indices` or a bounded `requested_rate_hz`. Echo Chamber converts
those requests into stimulus-isolator triggers and records the controller ID,
analysis channel, and active settings whenever physical output is armed.

The template is a complete working example: it requests one pulse after the
selected input remains above 0 mV continuously for 10 ms, then waits for the
signal to return to 0 mV or below before re-arming. It demonstrates state that
continues across processing blocks, absolute sample indices, invalid-sample and
stimulation masks, discontinuities, reset/drain behavior, and diagnostics.

To add a controller:

1. Copy `controllers/template.py`, rename its class and set its `name` to the
   new controller ID.
2. Add one entry to `controllers/controllers.json`, naming that module, class,
   and any editable parameters.
3. Restart Echo Chamber.

That registry entry is the single source used by the command line, runtime,
readiness checks, and GUI. No list in `echoChamber.py` or controller-specific
HTML should be edited. A minimal entry for a controller with no settings is:

```json
{
  "id": "new_controller",
  "display_name": "Positive for 10 ms",
  "module": "controllers.template",
  "class_name": "NewControllerTemplate",
  "requires_calibration": false,
  "parameters": [
    {"key": "analysis_channel", "label": "Analysis channel", "kind": "channel", "default": 0},
    {"key": "threshold_mv", "label": "Threshold (mV)", "kind": "number", "default": 0.0},
    {"key": "minimum_duration_ms", "label": "Minimum duration (ms)", "kind": "number", "default": 10.0, "minimum": 0.05}
  ]
}
```

Controller modules run inside the Echo Chamber process and must therefore be
trusted. Regardless of controller identity, all pulse requests go through the
same output-arming and stimulus-safety path.

