"""Built-in controller construction and settings validation."""
from __future__ import annotations

from typing import Any

from .pid import PIDController
from .rule import RuleController


RULE_CONTROLLER_DEFAULTS = {
    "upper_z": 3.0, "lower_z": 1.5, "band_hz": (100.0, 250.0), "analysis_channel": 0,
}
PID_CONTROLLER_DEFAULTS = {
    "kp": 0.0, "ki": 0.0, "kd": 0.0, "target_z": 0.0, "direction": 1,
    "max_rate_hz": 2.0, "update_ms": 5.0, "derivative_tau_s": 0.020,
    "band_hz": (100.0, 250.0), "analysis_channel": 0,
}


def controller_settings_for(controller: str, supplied: dict[str, Any] | None = None) -> dict[str, Any]:
    if controller not in {"rule", "pid"}:
        raise ValueError("settings are available only for Rule and PID controllers")
    defaults = RULE_CONTROLLER_DEFAULTS if controller == "rule" else PID_CONTROLLER_DEFAULTS
    value = dict(defaults)
    if supplied:
        unknown = set(supplied) - set(defaults)
        if unknown:
            raise ValueError(f"unknown {controller} settings: {sorted(unknown)}")
        value.update(supplied)
    band = value.get("band_hz")
    if not isinstance(band, (list, tuple)) or len(band) != 2:
        raise ValueError("band_hz must contain low and high frequencies")
    value["band_hz"] = tuple(float(item) for item in band)
    value["analysis_channel"] = int(value["analysis_channel"])
    return value


def complete_controller_settings(controller: str, supplied: dict[str, Any]) -> dict[str, Any]:
    defaults = (RULE_CONTROLLER_DEFAULTS if controller == "rule" else
                PID_CONTROLLER_DEFAULTS if controller == "pid" else None)
    if defaults is None:
        raise ValueError("settings are available only for Rule and PID controllers")
    missing = set(defaults) - set(supplied)
    if missing:
        raise ValueError(f"controller settings transaction is incomplete; missing {sorted(missing)}")
    return controller_settings_for(controller, supplied)


def build_controller(controller: str, sample_rate: float,
                     settings: dict[str, Any] | None = None) -> Any:
    values = controller_settings_for(controller, settings)
    return RuleController(sample_rate, **values) if controller == "rule" else PIDController(sample_rate, **values)

