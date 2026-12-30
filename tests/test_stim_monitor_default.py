import dataclasses

import echoChamber as app


def config(*arguments):
    return app.config_from_args(app.build_parser().parse_args(["--no-browser", *arguments]))


def test_ai7_is_monitored_by_default_and_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(app, "discover_ni_devices", lambda *a, **k: ())
    default = dataclasses.replace(config(), device="Dev2")
    assert default.physical_ai_channels == ("Dev2/ai0", "Dev2/ai1", "Dev2/ai7")
    assert config("--stim-monitor-ai", "").actual_stim_monitor_channel is None
    assert config("--mock").actual_stim_monitor_channel is None


def test_monitor_channel_chosen_as_lfp_input_is_not_listed_twice():
    chosen = app.AppConfig(device="Dev2", ai_channels=("Dev2/ai0", "Dev2/ai7"),
                           actual_stim_monitor_channel="ai7")
    assert chosen.physical_ai_channels == ("Dev2/ai0", "Dev2/ai7")
