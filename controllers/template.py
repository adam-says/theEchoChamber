"""Copy this file to start a new Echo Chamber pulse controller.

Controllers receive both acquired inputs. They return pulse requests only;
hardware selection, trigger voltage, pulse rendering, and safety remain owned by
Echo Chamber.
"""
from __future__ import annotations

from .types import ControllerAction, ControllerDiagnostics, ControllerInput, StepResult


class NewControllerTemplate:
    name = "new_controller"

    def __init__(self, sample_rate_hz: float, *, analysis_channel: int = 0) -> None:
        if analysis_channel not in (0, 1):
            raise ValueError("analysis_channel must be 0 or 1")
        self.sample_rate_hz = float(sample_rate_hz)
        self.analysis_channel = int(analysis_channel)

    def reset(self, *, keep_calibration: bool = False) -> None:
        """Clear controller-owned history at a stream or configuration boundary."""

    def drain(self) -> None:
        """Stop proposing output while an output transition is completed."""

    def step(self, data: ControllerInput) -> StepResult:
        # Both channels are always available as data.samples_mv[0] and [1].
        selected = data.samples_mv[self.analysis_channel]
        del selected  # Replace with the controller algorithm.
        action = ControllerAction()  # Or return pulse_events / pulse_rate.
        diagnostics = ControllerDiagnostics(
            controller=self.name, ready=True, calibrated=True,
            envelope_mv=float("nan"), baseline_mean_mv=float("nan"),
            baseline_std_mv=float("nan"), z_score=float("nan"),
            target_z=float("nan"), error=float("nan"), output_rate_hz=0.0,
            state="ready", generation=data.generation,
        )
        return StepResult(action, diagnostics)

