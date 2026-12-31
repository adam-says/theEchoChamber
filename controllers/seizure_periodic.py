"""Pulse at a fixed frequency from the start of a seizure-like event until activity calms down."""
from __future__ import annotations

from collections import deque

import numpy as np

from .calibration import CausalEnvelope
from .types import (ControllerAction, ControllerDiagnostics, ControllerInput, ControllerPlot,
                    PlotTrace, StepResult)


class SeizurePeriodicController:
    """Start after several discharges close together; stop once they are rare again.

    A discharge is the envelope at or above ``threshold_z``, counted at most once per 100 ms.
    """
    name = "seizure_periodic"

    def __init__(self, sample_rate_hz: float, *, frequency_hz: float = 1.0, threshold_z: float = 8.0,
                 start_discharges: float = 3, start_window_s: float = 1.0,
                 stop_discharges: float = 1, stop_window_s: float = 5.0,
                 band_hz: tuple[float, float] = (100.0, 250.0)) -> None:
        # Above 20 Hz the output cannot keep up and the input is never seen between pulses.
        if not 0 < frequency_hz <= 20:
            raise ValueError("frequency must be above 0 and at most 20 Hz")
        if not np.isfinite(threshold_z) or threshold_z <= 0:
            raise ValueError("discharge threshold must be above 0 SD")
        if start_discharges < 1 or stop_discharges < 0 or start_discharges % 1 or stop_discharges % 1:
            raise ValueError("discharge counts must be whole numbers: at least 1 to start, 0 to stop")
        if not 0 < start_window_s < float("inf") or not 0 < stop_window_s < float("inf"):
            raise ValueError("start and stop windows must be above 0 s")
        self.envelope = CausalEnvelope(sample_rate_hz, band_hz)
        # The default wait after a pulse (~190 ms) would hide the seizure's end above 5 Hz.
        # In the 2026-12-30 slice recordings z was back to normal 25 ms after the masked samples.
        self.envelope.feature_recovery_samples = round(0.025 * sample_rate_hz)
        self.frequency_hz, self.threshold_z = float(frequency_hz), float(threshold_z)
        self.period = sample_rate_hz / self.frequency_hz
        self.start_count, self.stop_count = int(start_discharges), int(stop_discharges)
        self.start_window = round(start_window_s * sample_rate_hz)
        self.stop_window = round(stop_window_s * sample_rate_hz)
        self.dead_time = round(0.1 * sample_rate_hz)
        self._source: tuple | None = None
        self.drain()

    def drain(self) -> None:
        self._origin: int | None = None  # sample where the current pulse train began
        self._next = 0
        self._discharges: deque[int] = deque(maxlen=max(self.start_count, self.stop_count + 1))

    def reset(self, *, keep_calibration: bool = False) -> None:
        self.envelope.reset(keep_baseline=keep_calibration)
        self.drain()

    def _pulses_until(self, end: int) -> list[int]:
        """Pulses due before ``end``; ends the train if activity calmed down before then."""
        if self._origin is None:
            return []
        calm_from = self._origin
        if len(self._discharges) > self.stop_count:
            calm_from = max(calm_from, self._discharges[-1 - self.stop_count])
        stop = calm_from + self.stop_window
        pulses = []
        while (index := self._origin + round(self._next * self.period)) < min(end, stop):
            pulses.append(index)
            self._next += 1
        if stop <= end:
            self.drain()
        return pulses

    def step(self, data: ControllerInput) -> StepResult:
        channel = data.analysis_channel_index
        samples = np.asarray(data.samples_mv[channel], dtype=np.float64)
        if data.sample_rate_hz != self.envelope.fs or data.validity_mask.size != samples.size:
            raise ValueError("input sample rate or validity mask does not match the controller")
        stim = (np.zeros(samples.size, bool) if data.stimulated_mask is None
                else np.asarray(data.stimulated_mask, bool))
        source = (data.region, channel, data.channel_labels[channel], data.roles[channel])
        last = self.envelope.last_index
        if ((self._source is not None and source != self._source)
                or (last is not None and data.first_sample_index != last + 1)
                or np.any(~data.validity_mask & ~stim) or not np.all(np.isfinite(samples))):
            self.reset()
        self._source = source

        baseline = self.envelope.baseline  # calibration finishing in this block counts from the next
        env = self.envelope.process(samples, data.first_sample_index, data.validity_mask, stim)
        mean, std = baseline or (float("nan"), float("nan"))
        z = (env - mean) / std
        pulses: list[int] = []
        for offset in np.flatnonzero(z >= self.threshold_z):
            index = data.first_sample_index + int(offset)
            if self._discharges and index - self._discharges[-1] < self.dead_time:
                continue
            pulses += self._pulses_until(index)
            self._discharges.append(index)
            if (self._origin is None and len(self._discharges) >= self.start_count
                    and index - self._discharges[-self.start_count] <= self.start_window):
                self._origin, self._next = index, 0
        pulses += self._pulses_until(data.first_sample_index + samples.size)

        ready = self.envelope.baseline is not None
        diag_mean, diag_std = self.envelope.baseline or (float("nan"), float("nan"))
        invalid = self.envelope.last_feature_invalid_sample_count
        return StepResult(
            ControllerAction(kind="pulse_events", pulse_sample_indices=tuple(pulses))
            if pulses else ControllerAction(),
            ControllerDiagnostics(
                self.name, ready, ready, float(env[-1]), diag_mean, diag_std, float(z[-1]),
                self.threshold_z, float(z[-1] - self.threshold_z),
                0.0 if self._origin is None else self.frequency_hz,
                "calibrating" if not ready else "waiting" if self._origin is None else "pulsing",
                data.generation,
                self.envelope.calibration_reason if not ready
                else "stimulus_feature_recovery" if invalid else "",
                invalid == 0, self.envelope.feature_recovery_samples,
                self.envelope.feature_recovery_remaining_samples,
                self.envelope.last_stimulated_sample_count, invalid),
            ControllerPlot("Activity envelope (SD above baseline)", (
                PlotTrace("Activity", z),
                PlotTrace("Discharge threshold", self.threshold_z))))
