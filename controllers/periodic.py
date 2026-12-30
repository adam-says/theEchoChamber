"""Open-loop control condition: one pulse every 1/frequency seconds, whatever the input does."""
from __future__ import annotations

from .types import ControllerAction, ControllerDiagnostics, ControllerInput, StepResult


class PeriodicController:
    name = "periodic"

    def __init__(self, sample_rate_hz: float, *, frequency_hz: float = 1.0) -> None:
        # The NI trigger call holds the output worker for up to ~27 ms per pulse;
        # an interval below 50 ms risks pulses being cancelled as busy.
        if not 0 < frequency_hz <= 20:
            raise ValueError("frequency must be above 0 and at most 20 Hz")
        self.frequency_hz = float(frequency_hz)
        self.period_samples = float(sample_rate_hz) / self.frequency_hz
        self.reset()

    def reset(self, *, keep_calibration: bool = False) -> None:
        self._origin: int | None = None
        self._next = 1

    def drain(self) -> None:
        pass

    def step(self, data: ControllerInput) -> StepResult:
        if self._origin is None:
            self._origin = data.first_sample_index
        end = data.first_sample_index + data.samples_mv.shape[1]
        pulses: list[int] = []
        # Counted from the origin, so rounding to samples never adds up to drift.
        while (index := self._origin + round(self._next * self.period_samples)) < end:
            pulses.append(index)
            self._next += 1
        nan = float("nan")
        return StepResult(
            ControllerAction(kind="pulse_events", pulse_sample_indices=tuple(pulses))
            if pulses else ControllerAction(),
            ControllerDiagnostics(
                controller=self.name, ready=True, calibrated=True, envelope_mv=nan,
                baseline_mean_mv=nan, baseline_std_mv=nan, z_score=nan, target_z=nan,
                error=nan, output_rate_hz=self.frequency_hz, state="periodic",
                generation=data.generation))
