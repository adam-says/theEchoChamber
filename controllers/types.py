"""Shared typed contract for interchangeable controller implementations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class ControllerInput:
    samples_mv: np.ndarray
    first_sample_index: int
    sample_rate_hz: float
    analysis_channel_index: int
    validity_mask: np.ndarray
    stimulated_mask: np.ndarray | None
    channel_labels: tuple[str, ...]
    roles: tuple[str, ...]
    latest_sample_index: int
    region: str
    generation: int
    feedback: "ActuatorFeedback | None" = None


@dataclass(frozen=True)
class ActuatorFeedback:
    accepted: bool
    reason: str = ""
    applied_rate_hz: float | None = None
    armed: bool = True


@dataclass(frozen=True)
class ControllerAction:
    kind: Literal["none", "pulse_events", "pulse_rate", "analog"] = "none"
    requested_rate_hz: float = 0.0
    analog_v: np.ndarray | None = None
    pulse_sample_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class ControllerDiagnostics:
    controller: str
    ready: bool
    calibrated: bool
    envelope_mv: float
    baseline_mean_mv: float
    baseline_std_mv: float
    z_score: float
    target_z: float
    error: float
    output_rate_hz: float
    state: str
    generation: int
    reason: str = ""
    feature_valid: bool = True
    feature_recovery_samples: int = 0
    feature_recovery_remaining_samples: int = 0
    stimulated_sample_count: int = 0
    feature_invalid_sample_count: int = 0


@dataclass(frozen=True)
class PlotTrace:
    """One line in the controller plot.

    An array with one value per input sample is drawn as a waveform (NaN leaves a
    gap); a single number is drawn as a dashed horizontal line.
    """
    label: str
    values: np.ndarray | float
    axis: Literal["left", "right"] = "left"


@dataclass(frozen=True)
class ControllerPlot:
    """What the third chart shows while this controller runs. Display only."""
    title: str
    traces: tuple[PlotTrace, ...]


@dataclass(frozen=True)
class StepResult:
    action: ControllerAction
    diagnostics: ControllerDiagnostics
    plot: ControllerPlot | None = None
