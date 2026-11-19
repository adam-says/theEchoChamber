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

New controllers also need a declarative `ControllerSpec` so the GUI can build
their settings without controller-specific HTML. Automatic external plug-in
discovery should only load trusted Python files: controller modules execute in
the Echo Chamber process and therefore have the same access as the application.

