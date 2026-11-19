"""Hardware discovery independent from acquisition task ownership."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DeviceInfo:
    name: str
    product_type: str
    serial_number: int | None
    ai_channels: tuple[str, ...]
    ao_channels: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "product_type": self.product_type,
            "serial_number": self.serial_number,
            "ai_channels": list(self.ai_channels),
            "ao_channels": list(self.ao_channels),
        }


def discover_ni_devices(nidaqmx_module: Any) -> tuple[DeviceInfo, ...]:
    """Return a stable snapshot of locally visible NI devices."""
    if nidaqmx_module is None:
        return ()
    system = nidaqmx_module.system.System.local()
    found: list[DeviceInfo] = []
    for device in system.devices:
        found.append(DeviceInfo(
            name=str(device.name),
            product_type=str(getattr(device, "product_type", "")),
            serial_number=getattr(device, "serial_num", None),
            ai_channels=tuple(str(channel.name) for channel in device.ai_physical_chans),
            ao_channels=tuple(str(channel.name) for channel in device.ao_physical_chans),
        ))
    return tuple(found)


def choose_ni_device(devices: tuple[DeviceInfo, ...], requested: str | None) -> DeviceInfo:
    """Resolve an override, or automatically select the sole connected board."""
    if requested:
        for device in devices:
            if device.name == requested:
                return device
        raise ValueError(
            f"NI device {requested!r} was not found; available={[device.name for device in devices]}"
        )
    if not devices:
        raise ValueError("no NI DAQ devices were detected")
    if len(devices) > 1:
        raise ValueError(
            "multiple NI DAQ devices were detected; choose one in Advanced Settings "
            f"or pass --device ({[device.name for device in devices]})"
        )
    return devices[0]


def short_channel_name(physical_name: str) -> str:
    """Convert Dev2/ai0 to the generic user-facing default AI0."""
    return physical_name.rsplit("/", 1)[-1].upper()

