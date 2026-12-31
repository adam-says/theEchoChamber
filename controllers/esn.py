"""Thin typed adapter around the existing ESN bridge and unchanged artifact."""
from __future__ import annotations

import numpy as np

from esn_bridge import EchoChamberEsnBridge
from .types import (ControllerAction, ControllerDiagnostics, ControllerInput, ControllerPlot,
                    PlotTrace, StepResult)


class EsnController:
    name = "esn"

    def __init__(self, bridge: EchoChamberEsnBridge):
        self.bridge = bridge
        self._last_clean: np.ndarray | None = None

    def configure(self, **kwargs) -> None:
        self.bridge.configure(**kwargs)

    @property
    def ready(self) -> bool:
        return True

    def reset(self, *, keep_calibration: bool = False) -> None:
        self.bridge.reset()
        self._last_clean = None

    def drain(self) -> None:
        return None

    def _without_artifacts(self, data: ControllerInput) -> np.ndarray:
        """Hold the last clean sample while a stimulus lasts.

        Otherwise each artifact raises the rolling threshold for a whole baseline window.
        """
        samples = data.samples_mv
        stim = data.stimulated_mask
        if stim is not None and np.any(stim):
            stim = np.asarray(stim, dtype=bool)
            held = np.zeros(samples.shape[0]) if self._last_clean is None else self._last_clean
            last = np.maximum.accumulate(np.where(stim, -1, np.arange(stim.size)))
            samples = np.where(last < 0, held[:, None], samples[:, last])
        self._last_clean = samples[:, -1].copy()
        return samples

    def step(self, data: ControllerInput) -> StepResult:
        if data.samples_mv.ndim != 2 or data.samples_mv.shape[1] != self.bridge.runtime_chunk_size:
            raise ValueError("input block shape does not match ESN bridge runtime chunk size")
        if not np.all(data.validity_mask):
            self.reset()
            action = ControllerAction()
        else:
            self.bridge.process(self._without_artifacts(data), ctx_index=data.analysis_channel_index, render_legacy=False)
            details = self.bridge.detailed_diagnostics()
            if self.bridge.stim_mode == "off":
                action = ControllerAction()
            elif self.bridge.stim_mode == "threshold_pulse":
                onset = data.first_sample_index + int(details.trigger_sample) if details.pulse_fired and details.trigger_sample is not None else None
                action = ControllerAction(kind="pulse_events", pulse_sample_indices=() if onset is None else (onset,))
            else:
                # Keep the existing bridge's conditioning and unit-to-AO conversion unchanged.
                values = details.passthrough_output
                if values is None:
                    raise RuntimeError("ESN bridge omitted its conditioned passthrough output")
                action = ControllerAction(kind="analog", analog_v=values.reshape(-1).copy())
        details = self.bridge.detailed_diagnostics()
        diag = ControllerDiagnostics(self.name, True, True, float("nan"), float("nan"), float("nan"),
            float("nan"), details.pulse_threshold, details.pulse_peak, 0.0, "active", data.generation,
            "threshold event" if details.pulse_fired else "")
        # The conditioned output is what the bridge compares with its threshold.
        waveform = (np.full(data.samples_mv.shape[1], np.nan) if details.conditioned_output is None
                    else details.conditioned_output.reshape(-1))
        traces = [PlotTrace("ESN output", waveform)]
        if self.bridge.pulse_polarity != "negative":
            traces.append(PlotTrace("Threshold +", details.pulse_threshold))
        if self.bridge.pulse_polarity != "positive":
            traces.append(PlotTrace("Threshold −", -details.pulse_threshold))
        return StepResult(action, diag, ControllerPlot("ESN generated waveform (offset removed)", tuple(traces)))
