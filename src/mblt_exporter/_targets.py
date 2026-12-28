"""Device names accepted by both the public API and the compiled exporter."""

from enum import Enum


class DeviceType(Enum):
    ARIES_RB = "aries-rb"
    ARIES_RC = "aries-rc"
    REGULUS_RA = "regulus-ra"
    REGULUS_RB = "regulus-rb"
    REGULUS_RB_USB = "regulus-rb-usb"
    REGULUS_RC = "regulus-rc"
    DEFAULT_DEVICE = ARIES_RB


DEFAULT_TARGET_DEVICE = DeviceType.DEFAULT_DEVICE.value
SUPPORTED_TARGET_DEVICES = tuple(device.value for device in DeviceType)


def resolve_target(name):
    if not isinstance(name, str) or name not in SUPPORTED_TARGET_DEVICES:
        choices = ", ".join(SUPPORTED_TARGET_DEVICES)
        raise ValueError(f"Invalid target_device {name!r}. Choose one of {choices}.")
    return DeviceType(name)
