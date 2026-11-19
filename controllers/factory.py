"""Compatibility exports for the registry-backed controller factory."""
from __future__ import annotations

from .registry import build_controller, complete_controller_settings, controller_settings_for

RULE_CONTROLLER_DEFAULTS = controller_settings_for("rule")
PID_CONTROLLER_DEFAULTS = controller_settings_for("pid")

