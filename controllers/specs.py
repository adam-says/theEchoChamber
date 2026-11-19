"""Declarative GUI and validation metadata for controller puzzle pieces."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class ParameterSpec:
    key: str
    label: str
    kind: Literal["number", "channel", "choice"]
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class ControllerSpec:
    controller_id: str
    display_name: str
    parameters: tuple[ParameterSpec, ...]
    requires_calibration: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


BUILTIN_CONTROLLER_SPECS = (
    ControllerSpec("none", "No controller", ()),
    ControllerSpec("rule", "Rule-based", (
        ParameterSpec("analysis_channel", "Analysis channel", "channel", 0),
        ParameterSpec("lower_z", "Lower SD", "number", 1.5, 0, 20, 0.1),
        ParameterSpec("upper_z", "Upper SD", "number", 3.0, 0.1, 20, 0.1),
        ParameterSpec("band_low_hz", "Band low (Hz)", "number", 100, 1, 9999, 1),
        ParameterSpec("band_high_hz", "Band high (Hz)", "number", 250, 2, 10000, 1),
    ), requires_calibration=True),
    ControllerSpec("pid", "PID", (
        ParameterSpec("analysis_channel", "Analysis channel", "channel", 0),
        ParameterSpec("kp", "Kp", "number", 0, 0, None, 0.01),
        ParameterSpec("ki", "Ki", "number", 0, 0, None, 0.01),
        ParameterSpec("kd", "Kd", "number", 0, 0, None, 0.01),
        ParameterSpec("target_z", "Target z", "number", 0, None, None, 0.1),
        ParameterSpec("band_low_hz", "Band low (Hz)", "number", 100, 1, 9999, 1),
        ParameterSpec("band_high_hz", "Band high (Hz)", "number", 250, 2, 10000, 1),
    ), requires_calibration=True),
    ControllerSpec("esn", "ESN", (
        ParameterSpec("analysis_channel", "Analysis channel", "channel", 0),
        ParameterSpec("pulse_threshold_std", "Threshold (SD)", "number", 3.0, 0.1, 20, 0.1),
        ParameterSpec("pulse_window_sec", "Baseline (s)", "number", 10, 1, 120, 1),
        ParameterSpec("pulse_polarity", "Detection polarity", "choice", "absolute",
                      choices=("absolute", "positive", "negative")),
    )),
)


def controller_catalog() -> list[dict[str, Any]]:
    return [spec.as_dict() for spec in BUILTIN_CONTROLLER_SPECS]

