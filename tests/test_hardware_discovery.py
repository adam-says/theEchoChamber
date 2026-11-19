from types import SimpleNamespace

import pytest

from echochamber.hardware import choose_ni_device, discover_ni_devices, short_channel_name


def device(name: str):
    return SimpleNamespace(
        name=name, product_type="USB-DAQ", serial_num=123,
        ai_physical_chans=[SimpleNamespace(name=f"{name}/ai0"), SimpleNamespace(name=f"{name}/ai1")],
        ao_physical_chans=[SimpleNamespace(name=f"{name}/ao0")],
    )


def test_discovery_reports_board_identity_and_physical_channels():
    module = SimpleNamespace(system=SimpleNamespace(
        System=SimpleNamespace(local=lambda: SimpleNamespace(devices=[device("Dev2")]))))
    found = discover_ni_devices(module)
    assert found[0].name == "Dev2"
    assert found[0].ai_channels == ("Dev2/ai0", "Dev2/ai1")
    assert found[0].ao_channels == ("Dev2/ao0",)


def test_single_board_is_automatic_but_multiple_boards_need_a_choice():
    one = discover_ni_devices(SimpleNamespace(system=SimpleNamespace(
        System=SimpleNamespace(local=lambda: SimpleNamespace(devices=[device("Dev2")])))))
    assert choose_ni_device(one, None).name == "Dev2"
    two = one + (one[0].__class__("Dev3", "USB-DAQ", 456,
                                  ("Dev3/ai0", "Dev3/ai1"), ("Dev3/ao0",)),)
    with pytest.raises(ValueError, match="multiple"):
        choose_ni_device(two, None)
    assert choose_ni_device(two, "Dev3").name == "Dev3"


def test_generic_default_name_comes_from_physical_channel():
    assert short_channel_name("Dev2/ai1") == "AI1"

