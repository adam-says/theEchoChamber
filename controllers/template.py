"""Copy this file to create a new Echo Chamber pulse controller.

Worked example
--------------
This controller requests one pulse when the selected input has remained above
0 mV continuously for 10 ms. It then waits for the signal to return to 0 mV or
below before it can request another pulse.

Controllers never write to the NI board directly. They receive both acquired
inputs in :class:`ControllerInput` and return a request in
:class:`ControllerAction`. Echo Chamber owns arming, trigger-waveform creation,
rate limits, voltage limits, AO scheduling, and recording.

To use this as a new controller:

1. Copy this file, for example to ``controllers/positive_10ms.py``.
2. Rename ``NewControllerTemplate`` and change ``name`` to a unique ID.
3. Change only the algorithm in ``step()`` and its private state as needed.
4. Add one matching entry to ``controllers/controllers.json``. Ordinary
   controllers do not declare a constructor or bridge type.
5. Restart Echo Chamber. No other application file should be edited.
"""
from __future__ import annotations

import math

import numpy as np

from .types import (ControllerAction, ControllerDiagnostics, ControllerInput, ControllerPlot,
                    PlotTrace, StepResult)


class NewControllerTemplate:
    """Example: pulse after the selected signal is above threshold for 10 ms."""

    # This ID must exactly match the "id" in controllers/controllers.json.
    name = "new_controller"

    def __init__(
        self,
        sample_rate_hz: float,
        *,
        threshold_mv: float = 0.0,
        minimum_duration_ms: float = 10.0,
    ) -> None:
        """Store settings and initialize controller-owned state.

        Echo Chamber supplies ``sample_rate_hz``. Every other keyword can be
        exposed automatically in the GUI by declaring it in controllers.json.
        """
        if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be finite and positive")
        if not math.isfinite(threshold_mv):
            raise ValueError("threshold_mv must be finite")
        if not math.isfinite(minimum_duration_ms) or minimum_duration_ms <= 0:
            raise ValueError("minimum_duration_ms must be finite and positive")

        self.sample_rate_hz = float(sample_rate_hz)
        self.threshold_mv = float(threshold_mv)
        self.minimum_duration_ms = float(minimum_duration_ms)
        self.required_samples = max(
            1, int(math.ceil(self.sample_rate_hz * self.minimum_duration_ms / 1_000.0))
        )
        self.reset()

    def reset(self, *, keep_calibration: bool = False) -> None:
        """Clear history at acquisition, source, or configuration boundaries.

        ``keep_calibration`` is part of the common controller contract. This
        example has no learned baseline, so the argument requires no action.
        """
        del keep_calibration
        self._consecutive_above = 0
        self._latched = False
        self._last_sample_index: int | None = None

    def drain(self) -> None:
        """Stop carrying a partly detected event across an output transition."""
        self._consecutive_above = 0

    def step(self, data: ControllerInput) -> StepResult:
        """Process one block and return zero or more absolute pulse positions."""
        samples = np.asarray(data.samples_mv, dtype=np.float64)
        valid = np.asarray(data.validity_mask, dtype=bool)
        if samples.ndim != 2 or samples.shape[0] != 2:
            raise ValueError("samples_mv must have shape (2, samples)")
        if valid.shape != (samples.shape[1],):
            raise ValueError("validity_mask must contain one value per sample")
        if not math.isclose(float(data.sample_rate_hz), self.sample_rate_hz):
            raise ValueError("input sample rate does not match this controller")

        # A discontinuity breaks the meaning of "continuous for 10 ms".
        if (self._last_sample_index is not None
                and data.first_sample_index != self._last_sample_index + 1):
            self._consecutive_above = 0
        self._last_sample_index = data.first_sample_index + samples.shape[1] - 1

        selected = samples[data.analysis_channel_index]
        stimulated = (
            np.zeros(selected.size, dtype=bool)
            if data.stimulated_mask is None
            else np.asarray(data.stimulated_mask, dtype=bool)
        )
        if stimulated.shape != selected.shape:
            raise ValueError("stimulated_mask must contain one value per sample")

        pulse_indices: list[int] = []
        for offset, value in enumerate(selected):
            usable = valid[offset] and not stimulated[offset] and math.isfinite(float(value))
            if not usable:
                # Invalid or stimulation-contaminated data cannot contribute
                # evidence toward the 10 ms requirement.
                self._consecutive_above = 0
                continue
            if value > self.threshold_mv:
                if not self._latched:
                    self._consecutive_above += 1
                    if self._consecutive_above >= self.required_samples:
                        pulse_indices.append(data.first_sample_index + offset)
                        self._latched = True
            else:
                # The signal has returned below threshold: re-arm.
                self._consecutive_above = 0
                self._latched = False

        action = (
            ControllerAction(kind="pulse_events", pulse_sample_indices=tuple(pulse_indices))
            if pulse_indices else ControllerAction()
        )
        last_value = (
            float(selected[-1])
            if selected.size and math.isfinite(float(selected[-1])) else float("nan")
        )
        diagnostics = ControllerDiagnostics(
            controller=self.name,
            ready=True,
            calibrated=True,  # No baseline calibration is required by this example.
            envelope_mv=last_value,
            baseline_mean_mv=float("nan"),
            baseline_std_mv=float("nan"),
            z_score=float("nan"),
            target_z=float("nan"),
            error=float("nan"),
            output_rate_hz=0.0,
            state=("latched" if self._latched else
                   "timing" if self._consecutive_above else "ready"),
            generation=data.generation,
            reason="",
            feature_valid=bool(np.all(valid & np.isfinite(selected) & ~stimulated)),
            stimulated_sample_count=int(np.count_nonzero(stimulated)),
            feature_invalid_sample_count=int(np.count_nonzero(~valid | ~np.isfinite(selected))),
        )
        # Third chart: whatever helps you see why this controller fires. Arrays (one value
        # per sample) are drawn as waveforms, single numbers as dashed lines.
        plot = ControllerPlot("Selected input (mV)", (
            PlotTrace("Input", selected),
            PlotTrace("Threshold", self.threshold_mv),
        ))
        return StepResult(action, diagnostics, plot)
