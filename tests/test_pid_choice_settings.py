import pytest

from controllers.registry import build_controller, complete_controller_settings, controller_settings_for


@pytest.mark.parametrize("direction", ["1", "-1"])
def test_pid_direction_from_browser_keeps_its_numeric_type(direction):
    submitted = {**controller_settings_for("pid"), "direction": direction}
    settings = complete_controller_settings("pid", submitted)
    assert build_controller("pid", 20_000, settings).direction == int(direction)


def test_invalid_pid_direction_is_rejected_by_the_catalog():
    with pytest.raises(ValueError, match="direction must be one of"):
        build_controller("pid", 20_000, {"direction": "invalid"})
