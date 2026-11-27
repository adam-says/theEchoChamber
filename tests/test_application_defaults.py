from __future__ import annotations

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
    assert args.ao_target_lead_ms == defaults.value("clocked_mock", "ao_target_lead_ms")
    assert args.ai == tuple(defaults.value("acquisition", "ai_channels"))
    assert args.ao == defaults.value("acquisition", "ao_channel")
    assert args.trigger_duration_ms == defaults.value("trigger", "duration_ms")
    assert args.port == defaults.value("interface", "port")

    assert config.sample_rate == defaults.value("acquisition", "sample_rate_hz")
    assert config.processing_block_ms == defaults.value("acquisition", "processing_block_ms")
    assert config.ao_target_lead_ms == defaults.value("clocked_mock", "ao_target_lead_ms")
    assert config.trigger_duration_ms == defaults.value("trigger", "duration_ms")
    assert config.record_dir == defaults.path("record_dir")


def test_compatibility_constants_are_derived_from_defaults() -> None:
    assert app.ESN_ARTIFACT == APP_DEFAULTS.path("model_artifact")
    assert app.DEFAULT_MOCK_REPLAY == APP_DEFAULTS.path("mock_replay")
    assert app.DEFAULT_HARDWARE_PROFILE == APP_DEFAULTS.path("hardware_profile")

