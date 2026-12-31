from __future__ import annotations

import json

import pytest

import echoChamber as app
from echochamber.defaults import APP_DEFAULTS, DEFAULTS_PATH, load_defaults


def test_defaults_file_is_the_shared_cli_and_app_config_source() -> None:
    defaults = load_defaults(DEFAULTS_PATH)
    args = app.build_parser().parse_args([])
    config = app.AppConfig()

    assert args.device == defaults.value("acquisition", "device")
    assert config.device == (args.device or "")
    assert args.sample_rate == defaults.value("acquisition", "sample_rate_hz")
    assert args.processing_block_ms == defaults.value("acquisition", "processing_block_ms")
    assert args.ai == tuple(defaults.value("acquisition", "ai_channels"))
    assert args.ao == defaults.value("acquisition", "ao_channel")
    assert args.trigger_duration_ms == defaults.value("trigger", "duration_ms")
    assert args.port == defaults.value("interface", "port")

    assert config.sample_rate == defaults.value("acquisition", "sample_rate_hz")
    assert config.processing_block_ms == defaults.value("acquisition", "processing_block_ms")
    assert config.trigger_duration_ms == defaults.value("trigger", "duration_ms")
    assert config.record_dir == defaults.path("record_dir")


def test_app_starts_with_the_lab_settings_but_cannot_stimulate_until_armed() -> None:
    args = app.build_parser().parse_args([])
    assert (args.trigger_duration_ms, args.trigger_refractory_s, args.pulse_threshold_std) == (1.0, 0.005, 4.0)
    assert json.loads(app.DEFAULT_HARDWARE_PROFILE.read_text())["amplifier_gain"] == [100.0, 100.0]
    assert tuple(app.AppConfig().amplifier_gain) == (100.0, 100.0)
    rule = app.controller_definition("rule").defaults
    pid = app.controller_definition("pid").defaults
    esn = {item["key"]: item["default"] for item in app.controller_definition("esn").parameters}
    # The ESN threshold is a runtime setting: the registry fills the field, defaults.json the app.
    assert esn["pulse_threshold_std"] == APP_DEFAULTS.value("esn", "pulse_threshold_std") == 4.0
    assert app.controller_definition("seizure_periodic").defaults["threshold_z"] == 8.0
    assert (rule["upper_z"], rule["lower_z"]) == (8.0, 1.5)
    assert (pid["kp"], pid["ki"], pid["kd"], pid["target_z"]) == (2.0, 0.0, 0.0, 8.0)

    state = app.RuntimeState(
        esn_ready=True, start_paused=False, electrode_labels=("AI0", "AI1"),
        analysis_channel_index=0, pulse_threshold_std=4.0, pulse_window_sec=10.0,
        finite_output=True, stim_gain=APP_DEFAULTS.value("trigger", "level_v"))
    snapshot = state.snapshot()
    assert (snapshot.stim_gain, snapshot.trigger_duration_ms, snapshot.trigger_refractory_s) == (5.0, 1.0, 0.005)
    assert snapshot.stim_mode == "off" and not snapshot.armed
    state.set_mode("closed-loop")
    with pytest.raises(ValueError, match="select a controller"):
        state.set_armed(True)
    state.set_controller("periodic")
    assert not state.snapshot().armed


def test_compatibility_constants_are_derived_from_defaults() -> None:
    assert app.ESN_ARTIFACT == APP_DEFAULTS.path("model_artifact")
    assert app.DEFAULT_MOCK_REPLAY == APP_DEFAULTS.path("mock_replay")
    assert app.DEFAULT_HARDWARE_PROFILE == APP_DEFAULTS.path("hardware_profile")

