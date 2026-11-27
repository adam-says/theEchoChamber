"""Validated single source for Echo Chamber application defaults."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULTS_PATH = ROOT / "config" / "defaults.json"


@dataclass(frozen=True)
class ApplicationDefaults:
    document: dict[str, Any]

    def value(self, section: str, key: str) -> Any:
        return self.document[section][key]

    def path(self, key: str) -> Path:
        return ROOT / str(self.value("paths", key))


def load_defaults(path: Path = DEFAULTS_PATH) -> ApplicationDefaults:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("format_tag") != "echo-chamber-application-defaults-v1":
        raise ValueError("unsupported application defaults format")
    required = {
        "paths": ("model_artifact", "mock_replay", "hardware_profile", "record_dir"),
        "acquisition": ("device", "ai_channels", "ao_channel", "amplifier_gain", "sample_rate_hz",
                        "processing_block_ms", "terminal_configuration"),
        "clocked_mock": ("ao_target_lead_ms",),
        "esn": ("passthrough_dc_block_hz", "pulse_threshold_std", "pulse_window_sec",
                "pulse_polarity", "backend"),
        "trigger": ("duration_ms", "polarity", "refractory_s"),
        "recording": ("logger_queue_blocks", "batch_s", "flush_s"),
        "interface": ("host", "port", "visual_downsample", "update_interval_s",
                      "queue_packets", "open_browser", "start_paused"),
        "runtime": ("watchdog_timeout_s", "mock_overload_ms", "default_controller",
                    "allow_sustained_output_for_dry_test"),
        "safety_fallback": ("max_command_v", "max_slew_v_per_s", "max_abs_area_v_s",
                            "area_window_s", "max_active_fraction", "active_threshold_v",
                            "max_consecutive_active_s"),
    }
    for section, keys in required.items():
        values = document.get(section)
        if not isinstance(values, dict):
            raise ValueError(f"application defaults section {section!r} is missing")
        missing = [key for key in keys if key not in values]
        if missing:
            raise ValueError(f"application defaults {section!r} is missing {missing}")
    if len(document["acquisition"]["ai_channels"]) != 2:
        raise ValueError("default acquisition requires exactly two AI channels")
    device = document["acquisition"]["device"]
    if device is not None and (not isinstance(device, str) or not device.strip()):
        raise ValueError("default acquisition device must be null or a non-empty NI device name")
    return ApplicationDefaults(document)


APP_DEFAULTS = load_defaults()

