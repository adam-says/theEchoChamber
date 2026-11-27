"""The Echo Chamber

Main script.
This module intentionally treats ``esn`` as a read-only black box.  It adds the
hardware, safety, recording, monitoring, and test boundaries around it.

Recording format
----------------
Each recording is one portable HDF5 file containing compressed ``float32`` AI
and AO signals, calibration metadata, block-rate diagnostics, and sparse event
tables. Writes are batched on a dedicated thread so file I/O never runs in the
acquisition path.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import datetime as dt
import hashlib
import json
import logging
import math
import os
import queue
import re
import signal
import sys
import threading
import time
import traceback
import webbrowser
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Optional

# The runtime ESN consists of very small matrix operations.  Allowing a BLAS
# library to create a worker pool for them is slower than one thread and can
# starve the NI AO scheduler.  These must be set before NumPy/SciPy load.
for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_env] = "1"

import h5py
import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed
from controllers import (
    ActuatorFeedback, ControllerAction, ControllerInput, EsnController, PulseAoOutcome, PulseEvent, PulsePlan,
    PIDController, PulseActuator, RuleController,
    controller_catalog,
    PID_CONTROLLER_DEFAULTS, RULE_CONTROLLER_DEFAULTS, build_controller,
    complete_controller_settings, controller_settings_for,
    controller_definition, controller_definitions, controller_ids,
)
from echochamber.hardware import DeviceInfo, choose_ni_device, discover_ni_devices, short_channel_name
from echochamber.cli import build_parser as build_cli_parser
from echochamber.defaults import APP_DEFAULTS
from replay import load_replay

try:
    import nidaqmx
    from nidaqmx.constants import (
        AcquisitionType,
        RegenerationMode,
        TerminalConfiguration,
    )
    from nidaqmx.stream_readers import AnalogMultiChannelReader
    from nidaqmx.stream_writers import AnalogSingleChannelWriter

    HAS_NIDAQMX = True
except (ImportError, OSError):
    nidaqmx = None
    AcquisitionType = RegenerationMode = TerminalConfiguration = None
    AnalogMultiChannelReader = AnalogSingleChannelWriter = None
    HAS_NIDAQMX = False


LOG = logging.getLogger("echoChamber")
LOG_FORMAT = "%(asctime)s %(levelname)s %(threadName)s %(message)s"
BASE_DIR: Final = Path(__file__).resolve().parent
ESN_ARTIFACT: Final = APP_DEFAULTS.path("model_artifact")
DEFAULT_MOCK_REPLAY: Final = APP_DEFAULTS.path("mock_replay")
DEFAULT_HARDWARE_PROFILE: Final = APP_DEFAULTS.path("hardware_profile")
H5_FORMAT_TAG: Final = "echoChamber_H5_v6"
VALID_MODES: Final = {"control", "closed-loop"}
VALID_STIM_MODES: Final = {"off", "threshold_pulse"}
# Scope/dummy-load tests only. Set this back to False before connecting AO to
# an isolator, electrode, or any biological preparation.
DRY_TEST_ALLOW_SUSTAINED_AO = APP_DEFAULTS.value(
    "runtime", "allow_sustained_output_for_dry_test")
# Removes the ESN prediction's DC baseline before passthrough gain/AO. Set to
# 0.0 only to compare the raw model output on a scope.
DEFAULT_PASSTHROUGH_DC_BLOCK_HZ = APP_DEFAULTS.value("esn", "passthrough_dc_block_hz")
# Pulse fires when the ESN output peak exceeds its recent mean by this many
# standard deviations. Scope-testing default; validate before stimulation.
DEFAULT_PULSE_THRESHOLD_STD = APP_DEFAULTS.value("esn", "pulse_threshold_std")
# Length of the rolling ESN-output baseline used by threshold-pulse mode.
# It is collected continuously in all closed-loop stimulation modes.
DEFAULT_PULSE_WINDOW_SEC = APP_DEFAULTS.value("esn", "pulse_window_sec")
_ACQUISITION_DEFAULTS = APP_DEFAULTS.document["acquisition"]
_TRIGGER_DEFAULTS = APP_DEFAULTS.document["trigger"]
_RECORDING_DEFAULTS = APP_DEFAULTS.document["recording"]
_INTERFACE_DEFAULTS = APP_DEFAULTS.document["interface"]
_RUNTIME_DEFAULTS = APP_DEFAULTS.document["runtime"]
_SAFETY_DEFAULTS = APP_DEFAULTS.document["safety_fallback"]


@dataclass(frozen=True)
class SafetyConfig:
    """Independent limits applied after the unmodified ESN runtime."""
# CONFIRMED PENDING TEST: these are the current ISO-Flex/pulse-mode working
# values. They must be checked on the NI rig with a scope or dummy load; the
# application warns but does not block hardware testing with them.

    max_command_v: float = _SAFETY_DEFAULTS["max_command_v"]
    max_slew_v_per_s: float = _SAFETY_DEFAULTS["max_slew_v_per_s"] # Not needed for pulse only
    max_abs_area_v_s: float = _SAFETY_DEFAULTS["max_abs_area_v_s"] # Not needed for pulse only
    area_window_s: float = _SAFETY_DEFAULTS["area_window_s"]
    max_active_fraction: float = _SAFETY_DEFAULTS["max_active_fraction"]
    active_threshold_v: float = _SAFETY_DEFAULTS["active_threshold_v"] # Value specific for the ISO-Flex
    max_consecutive_active_s: float = _SAFETY_DEFAULTS["max_consecutive_active_s"]
    isolator_command_v_per_output_unit: Optional[float] = None
    allow_sustained_output_for_dry_test: bool = False

    def validate(self) -> None:
        positive = {
            "max_command_v": self.max_command_v,
            "max_slew_v_per_s": self.max_slew_v_per_s,
            "max_abs_area_v_s": self.max_abs_area_v_s,
            "area_window_s": self.area_window_s,
            "max_consecutive_active_s": self.max_consecutive_active_s,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.max_active_fraction <= 1:
            raise ValueError("max_active_fraction must be in (0, 1]")
        if not math.isfinite(self.active_threshold_v) or not 0 < self.active_threshold_v <= self.max_command_v:
            raise ValueError("active_threshold_v must be in (0, max_command_v]")
        if self.isolator_command_v_per_output_unit is not None:
            raise ValueError(
                "isolator_command_v_per_output_unit is obsolete; express the single conversion "
                "with ao_command_gain_v_per_esn_unit"
            )


def pulse_amplitude_limit_v(safety: SafetyConfig, sample_rate_hz: int,
                            *, pulse_duration_ms: float = _TRIGGER_DEFAULTS["duration_ms"],
                            pulse_frequency_hz: float = 100.0,
                            refractory_s: float = _TRIGGER_DEFAULTS["refractory_s"],
                            max_rate_hz: float = 2.0) -> float:
    """Cap a digital isolator trigger by voltage, width, and duty constraints.

    Rectangular logic triggers intentionally have fast edges and non-zero area;
    the analog waveform slew/area limits therefore do not apply to this path.
    """
    limit = safety.max_command_v
    if not safety.allow_sustained_output_for_dry_test:
        if pulse_duration_ms / 1000.0 > safety.max_consecutive_active_s:
            return 0.0
        if max_rate_hz * pulse_duration_ms / 1000.0 > safety.max_active_fraction:
            return 0.0
    return max(0.0, float(limit))


@dataclass(frozen=True)
class AppConfig:
    device: str = _ACQUISITION_DEFAULTS["device"] or ""
    ai_channels: tuple[str, str] = tuple(_ACQUISITION_DEFAULTS["ai_channels"])
    ao_channel: str = _ACQUISITION_DEFAULTS["ao_channel"]
    hardware_inventory: tuple[DeviceInfo, ...] = ()
    electrode_labels: tuple[str, str] = tuple(
        str(channel).upper() for channel in _ACQUISITION_DEFAULTS["ai_channels"])
    source_channel_regions: Optional[tuple[str, str]] = None
    # MultiClamp Primary Output voltage gain (output mV / electrode mV).
    # Electrode-referred input is therefore DAQ_V * 1000 / gain, in mV.
    # CONFIRMED PENDING TEST: use gain 10 until the reported "100 mV/mV"
    # setting (which would imply gain 100) is checked on the amplifier.
    amplifier_gain: tuple[float, float] = tuple(_ACQUISITION_DEFAULTS["amplifier_gain"])
    # AO remains a voltage command. This maps one numeric ESN output unit
    # (currently assumed to be mV) to NI AO volts before the UI stim gain.
    # CONFIRMED PENDING TEST: one NI AO volt per physical ESN output unit.
    ao_command_gain_v_per_esn_unit: float = _ACQUISITION_DEFAULTS["ao_command_gain_v_per_esn_unit"]
    # Input selected by controllers that analyze one of the acquired channels.
    analysis_channel_index: int = _ACQUISITION_DEFAULTS["analysis_channel_index"]
    sample_rate: int = _ACQUISITION_DEFAULTS["sample_rate_hz"]
    processing_block_ms: float = _ACQUISITION_DEFAULTS["processing_block_ms"]
    ai_driver_buffer_ms: float = _ACQUISITION_DEFAULTS["ai_driver_buffer_ms"]
    ai_queue_ms: float = _ACQUISITION_DEFAULTS["ai_queue_ms"]
    measure_ai_backlog: bool = False
    bench_ao_edge: tuple[str, str] | None = None
    ao_target_lead_ms: float = APP_DEFAULTS.value("clocked_mock", "ao_target_lead_ms")
    stimulation_recovery_ms: float = _ACQUISITION_DEFAULTS["stimulation_recovery_ms"]
    passthrough_dc_block_hz: float = DEFAULT_PASSTHROUGH_DC_BLOCK_HZ
    pulse_threshold_std: float = DEFAULT_PULSE_THRESHOLD_STD
    pulse_window_sec: float = DEFAULT_PULSE_WINDOW_SEC
    # CONFIRMED PENDING TEST: trigger either positive or negative excursions.
    pulse_polarity: str = APP_DEFAULTS.value("esn", "pulse_polarity")
    trigger_duration_ms: float = _TRIGGER_DEFAULTS["duration_ms"]
    trigger_polarity: str = _TRIGGER_DEFAULTS["polarity"]
    trigger_refractory_s: float = _TRIGGER_DEFAULTS["refractory_s"]
    esn_backend: str = APP_DEFAULTS.value("esn", "backend")
    model_artifact: Path = ESN_ARTIFACT
    controller: str = _RUNTIME_DEFAULTS["default_controller"]
    controller_config: Optional[Path] = None
    controller_settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    hardware_profile: Optional[Path] = None
    ai_min_v: float = _ACQUISITION_DEFAULTS["ai_min_v"]
    ai_max_v: float = _ACQUISITION_DEFAULTS["ai_max_v"]
    terminal_config: str = _ACQUISITION_DEFAULTS["terminal_configuration"]
    visual_downsample: int = _INTERFACE_DEFAULTS["visual_downsample"]
    ui_interval_s: float = _INTERFACE_DEFAULTS["update_interval_s"]
    ws_host: str = _INTERFACE_DEFAULTS["host"]
    ws_port: int = _INTERFACE_DEFAULTS["port"]
    record_dir: Path = APP_DEFAULTS.path("record_dir")
    logger_queue_blocks: int = _RECORDING_DEFAULTS["logger_queue_blocks"]
    recorder_batch_s: float = _RECORDING_DEFAULTS["batch_s"]
    recorder_flush_s: float = _RECORDING_DEFAULTS["flush_s"]
    ui_queue_packets: int = _INTERFACE_DEFAULTS["queue_packets"]
    watchdog_timeout_s: float = _RUNTIME_DEFAULTS["watchdog_timeout_s"]
    mock_replay: Optional[Path] = None
    mock_replay_data: Any = field(default=None, repr=False, compare=False)
    actual_stim_monitor_channel: Optional[str] = None
    start_paused: bool = _INTERFACE_DEFAULTS["start_paused"]
    open_browser: bool = _INTERFACE_DEFAULTS["open_browser"]
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    @property
    def physical_ai_channels(self) -> tuple[str, ...]:
        channels = tuple(self._physical(c) for c in self.ai_channels)
        if self.actual_stim_monitor_channel:
            channels += (self._physical(self.actual_stim_monitor_channel),)
        return channels

    @property
    def physical_ao_channel(self) -> str:
        return self._physical(self.ao_channel)

    @property
    def chunk_size(self) -> int:
        return int(round(self.sample_rate * self.processing_block_ms / 1_000.0))

    @property
    def ao_lead_samples(self) -> int:
        return int(round(self.sample_rate * self.ao_target_lead_ms / 1_000.0))

    @property
    def ao_lead_chunks(self) -> int:
        return self.ao_lead_samples // self.chunk_size

    @property
    def ao_deadline_samples(self) -> int:
        """Derived safe-command deadline; not an experiment setting."""
        return max(2 * self.chunk_size, self.ao_lead_samples // 2)

    def _physical(self, channel: str) -> str:
        return channel if "/" in channel else f"{self.device}/{channel}"

    def validate(self, *, clocked_ao: bool = True) -> None:
        if len(self.ai_channels) != 2 or len(set(self.ai_channels)) != 2:
            raise ValueError("exactly two distinct LFP AI channels are required")
        if len(self.amplifier_gain) != 2 or not all(
            math.isfinite(value) and value > 0 for value in self.amplifier_gain
        ):
            raise ValueError("two finite positive amplifier gains are required")
        if not math.isfinite(self.ao_command_gain_v_per_esn_unit) or self.ao_command_gain_v_per_esn_unit <= 0:
            raise ValueError("AO command gain must be finite and positive")
        if self.analysis_channel_index not in (0, 1):
            raise ValueError("analysis channel index must be 0 or 1")
        if self.source_channel_regions is not None and len(self.source_channel_regions) != 2:
            raise ValueError("source_channel_regions must contain exactly two labels")
        if self.sample_rate <= 0:
            raise ValueError("sample rate must be positive")
        if not math.isfinite(self.processing_block_ms) or self.processing_block_ms <= 0:
            raise ValueError("processing_block_ms must be finite and positive")
        exact_chunk_samples = self.sample_rate * self.processing_block_ms / 1_000.0
        if not math.isclose(exact_chunk_samples, round(exact_chunk_samples)):
            raise ValueError("processing_block_ms must resolve to a whole number of samples")
        if not all(math.isfinite(value) and value > 0
                   for value in (self.ai_driver_buffer_ms, self.ai_queue_ms)):
            raise ValueError("AI buffer durations must be finite and positive")
        if clocked_ao:
            if not math.isfinite(self.ao_target_lead_ms) or self.ao_target_lead_ms <= 0:
                raise ValueError("ao_target_lead_ms must be finite and positive")
            exact_lead_samples = self.sample_rate * self.ao_target_lead_ms / 1_000.0
            if not math.isclose(exact_lead_samples, round(exact_lead_samples)):
                raise ValueError("ao_target_lead_ms must resolve to a whole number of samples")
            if self.ao_lead_samples % self.chunk_size:
                raise ValueError("AO target lead must resolve to a whole number of processing chunks")
            if self.ao_lead_chunks < 4:
                raise ValueError("AO target lead must contain at least four processing chunks")
        if not math.isfinite(self.stimulation_recovery_ms) or self.stimulation_recovery_ms < 0:
            raise ValueError("stimulation_recovery_ms must be finite and non-negative")
        if self.passthrough_dc_block_hz < 0:
            raise ValueError("passthrough_dc_block_hz must be non-negative")
        if not math.isfinite(self.pulse_threshold_std) or self.pulse_threshold_std <= 0:
            raise ValueError("pulse_threshold_std must be finite and positive")
        if not math.isfinite(self.pulse_window_sec) or self.pulse_window_sec < 1:
            raise ValueError("pulse_window_sec must be finite and at least one second")
        if self.pulse_polarity not in {"absolute", "positive", "negative"}:
            raise ValueError("pulse_polarity must be absolute, positive, or negative")
        if (not math.isfinite(self.trigger_duration_ms) or self.trigger_duration_ms <= 0
                or not math.isfinite(self.trigger_refractory_s) or self.trigger_refractory_s < 0
                or self.trigger_polarity not in {"active_high", "active_low"}):
            raise ValueError("invalid stimulus-isolator trigger configuration")
        if self.esn_backend not in {"auto", "numpy", "numba"}:
            raise ValueError("esn_backend must be auto, numpy, or numba")
        if self.controller not in controller_ids():
            raise ValueError(f"controller must be one of {controller_ids()}")
        if self.controller_config is not None and not self.controller_config.is_file():
            raise FileNotFoundError(self.controller_config)
        if self.mock_replay_data is not None and self.mock_replay_data.sample_rate_hz != self.sample_rate:
            raise ValueError("mock replay sample rate must match configured sample rate")
        if self.sample_rate % 2_000 or self.chunk_size % (self.sample_rate // 2_000):
            raise ValueError("configuration is incompatible with the fixed ESN runtime")
        if self.ai_min_v >= self.ai_max_v:
            raise ValueError("invalid AI range")
        if self.visual_downsample <= 0 or self.logger_queue_blocks <= 0:
            raise ValueError("queue and downsample values must be positive")
        if not math.isfinite(self.recorder_batch_s) or self.recorder_batch_s <= 0:
            raise ValueError("recorder_batch_s must be finite and positive")
        if not math.isfinite(self.recorder_flush_s) or self.recorder_flush_s <= 0:
            raise ValueError("recorder_flush_s must be finite and positive")
        self.safety.validate()


@dataclass(frozen=True)
class StateSnapshot:
    running: bool
    acquiring: bool
    recording: bool
    mode: str
    stim_mode: str
    stim_gain: float
    pulse_threshold_std: float
    pulse_window_sec: float
    pulse_polarity: str
    armed: bool
    fault: Optional[str]
    esn_ready: bool
    electrode_labels: tuple[str, str]
    analysis_channel_index: int
    controller: str = "none"
    generation: int = 0
    controller_ready: bool = False
    transition_pending: bool = False
    controller_calibrated: bool = False
    calibration_epoch: int = 0
    controller_settings: tuple[tuple[str, Any], ...] = ()
    input_mapping_locked: bool = False
    trigger_duration_ms: float = _TRIGGER_DEFAULTS["duration_ms"]
    trigger_polarity: str = _TRIGGER_DEFAULTS["polarity"]
    trigger_refractory_s: float = _TRIGGER_DEFAULTS["refractory_s"]
    hardware_revision: int = 0
    output_ready: bool = True

    @property
    def waveform_key(self) -> tuple[float, float, str]:
        return self.stim_gain, self.trigger_duration_ms, self.trigger_polarity


def state_message(snapshot: StateSnapshot) -> dict[str, Any]:
    """Authoritative UI state returned after every command."""
    return {
        "is_recording": snapshot.recording,
        "is_acquiring": snapshot.acquiring,
        "mode": snapshot.mode,
        "controller": snapshot.controller,
        "controller_ready": snapshot.controller_ready,
        "controller_calibrated": snapshot.controller_calibrated,
        "controller_settings": dict(snapshot.controller_settings),
        "transition_pending": snapshot.transition_pending,
        "config_generation": snapshot.generation,
        "stim_mode": snapshot.stim_mode,
        "stim_gain": snapshot.stim_gain,
        "pulse_threshold_std": snapshot.pulse_threshold_std,
        "pulse_window_sec": snapshot.pulse_window_sec,
        "pulse_polarity": snapshot.pulse_polarity,
        "armed": snapshot.armed,
        "fault": snapshot.fault,
        "esn_ready": snapshot.esn_ready,
        "channels": list(snapshot.electrode_labels),
        "analysis_channel": snapshot.analysis_channel_index,
        "input_mapping_locked": snapshot.input_mapping_locked,
        "trigger_duration_ms": snapshot.trigger_duration_ms,
        "trigger_polarity": snapshot.trigger_polarity,
        "trigger_refractory_s": snapshot.trigger_refractory_s,
        "output_ready": snapshot.output_ready,
    }


class RuntimeState:
    def __init__(self, *, esn_ready: bool, start_paused: bool,
                 electrode_labels: tuple[str, str], analysis_channel_index: int,
                 pulse_threshold_std: float, pulse_window_sec: float,
                 pulse_polarity: str = "absolute", controller: str = "none",
                 controller_ready: Optional[dict[str, bool]] = None,
                 controller_settings: Optional[dict[str, dict[str, Any]]] = None,
                 pulse_max_amplitude_v: float = _SAFETY_DEFAULTS["max_command_v"],
                 input_mapping_locked: bool = False,
                 trigger_duration_ms: float = _TRIGGER_DEFAULTS["duration_ms"],
                 trigger_polarity: str = _TRIGGER_DEFAULTS["polarity"],
                 trigger_refractory_s: float = _TRIGGER_DEFAULTS["refractory_s"],
                 finite_output: bool = False) -> None:
        self._lock = threading.RLock()
        self._running = True
        self._acquiring = not start_paused
        self._recording = False
        self._mode = "control"
        self._stim_mode = "off"
        self._stim_gain = 0.0
        self.finite_output = finite_output
        self._loaded_waveform_key = None
        self._pulse_threshold_std = pulse_threshold_std
        self._pulse_window_sec = pulse_window_sec
        self._pulse_polarity = pulse_polarity
        self._armed = False
        self._fault: Optional[str] = None
        self._esn_ready = esn_ready
        self._controller = controller
        default_ready = {
            item.controller_id: (esn_ready if item.constructor == "esn_bridge" else True)
            for item in controller_definitions()
        }
        self._controller_ready = {**default_ready, **(controller_ready or {})}
        self._controller_calibrated = {
            item.controller_id: not item.requires_calibration
            for item in controller_definitions()
        }
        self._generation = 0
        self._transition_pending = False
        self._calibration_epoch = 0
        self._pulse_max_amplitude_v = float(pulse_max_amplitude_v)
        self._controller_settings = {name: dict(value) for name, value in (controller_settings or {}).items()}
        self._input_mapping_locked = bool(input_mapping_locked)
        self._trigger_duration_ms = float(trigger_duration_ms)
        self._trigger_polarity = str(trigger_polarity)
        self._trigger_refractory_s = float(trigger_refractory_s)
        self._prepared_controllers: dict[str, Any] = {}
        self._settings_revisions: dict[str, int] = {name: 0 for name in self._controller_settings}
        self._installed_settings_revisions: dict[str, int] = dict(self._settings_revisions)
        self._prepared_settings_revisions: dict[str, int] = {}
        self._electrode_labels = electrode_labels
        self._analysis_channel_index = analysis_channel_index
        self._hardware_revision = 0

    def snapshot(self) -> StateSnapshot:
        with self._lock:
            return StateSnapshot(
                self._running,
                self._acquiring,
                self._recording,
                self._mode,
                self._stim_mode,
                self._stim_gain,
                self._pulse_threshold_std,
                self._pulse_window_sec,
                self._pulse_polarity,
                self._armed,
                self._fault,
                self._esn_ready,
                self._electrode_labels,
                self._analysis_channel_index,
                self._controller,
                self._generation,
                self._controller_ready.get(self._controller, False),
                self._transition_pending,
                self._controller_calibrated.get(self._controller, False),
                self._calibration_epoch,
                tuple(sorted(self._controller_settings.get(self._controller, {}).items())),
                self._input_mapping_locked,
                self._trigger_duration_ms,
                self._trigger_polarity,
                self._trigger_refractory_s,
                self._hardware_revision,
                not self.finite_output or self._loaded_waveform_key == (
                    self._stim_gain, self._trigger_duration_ms, self._trigger_polarity),
            )

    def mark_waveform_loaded(self, key: tuple[float, float, str] | None) -> None:
        with self._lock:
            if key is None or key == self.snapshot().waveform_key:
                self._loaded_waveform_key = key

    def set_output_settings(self, *, amplitude_v: float, duration_ms: float,
                            polarity: str, refractory_s: float) -> None:
        if not all(math.isfinite(value) for value in (amplitude_v, duration_ms, refractory_s)):
            raise ValueError("trigger level, duration, and minimum interval must be finite numbers")
        if not 0 <= amplitude_v <= self._pulse_max_amplitude_v:
            raise ValueError(
                f"trigger level must be between 0 and {self._pulse_max_amplitude_v:g} V")
        if duration_ms <= 0:
            raise ValueError("trigger duration must be greater than 0 ms")
        if refractory_s < 0:
            raise ValueError("trigger minimum interval cannot be negative")
        if polarity not in {"active_high", "active_low"}:
            raise ValueError("trigger polarity must be active_high or active_low")
        with self._lock:
            if self._armed:
                raise ValueError("disarm output before changing trigger settings")
            if (amplitude_v, duration_ms, polarity) != self.snapshot().waveform_key:
                self._loaded_waveform_key = None
            changed = (float(amplitude_v), float(duration_ms), polarity, float(refractory_s)) != (
                self._stim_gain, self._trigger_duration_ms, self._trigger_polarity,
                self._trigger_refractory_s)
            self._stim_gain = float(amplitude_v)
            self._trigger_duration_ms = float(duration_ms)
            self._trigger_polarity = polarity
            self._trigger_refractory_s = float(refractory_s)
            self._stim_mode = "off" if self._controller == "none" else "threshold_pulse"
            if changed:
                self._generation += 1
                self._transition_pending = True

    def lock_input_mapping(self) -> None:
        with self._lock:
            self._input_mapping_locked = True

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._acquiring = False
            self._mode = "control"
            self._armed = False

    def set_acquiring(self, value: bool) -> None:
        with self._lock:
            if self._fault and value:
                raise ValueError("cannot start acquisition while faulted")
            value = bool(value)
            if value and not self._acquiring:
                self._generation += 1
                self._transition_pending = True
                self._calibration_epoch += 1
                for item in controller_definitions():
                    if item.requires_calibration:
                        self._controller_calibrated[item.controller_id] = False
            elif not value and self._acquiring:
                self._generation += 1
                self._transition_pending = True
                self._armed = False
            self._acquiring = value
            if not value:
                self._armed = False

    def set_recording(self, value: bool) -> None:
        with self._lock:
            self._recording = bool(value)

    def set_mode(self, mode: str) -> bool:
        if mode not in VALID_MODES:
            raise ValueError(f"invalid mode: {mode}")
        with self._lock:
            if mode == "closed-loop" and self._controller != "none" and not self._controller_ready.get(self._controller, False):
                raise ValueError(f"closed-loop unavailable: {self._controller} controller is not ready")
            if mode == "closed-loop" and self._fault:
                raise ValueError("closed-loop unavailable while faulted")
            changed = self._mode != mode
            self._mode = mode
            if changed:
                self._generation += 1
                self._transition_pending = True
                self._armed = False
            if mode != "closed-loop":
                self._armed = False
            return changed

    def set_stim(self, stim_mode: str, gain: float, max_gain: float | None = None) -> None:
        if self.finite_output:
            raise ValueError("change trigger settings in Advanced Settings")
        if stim_mode not in VALID_STIM_MODES:
            raise ValueError(f"invalid stimulation mode: {stim_mode}")
        if max_gain is None:
            max_gain = self._pulse_max_amplitude_v
        if not math.isfinite(gain) or not 0 <= gain <= max_gain:
            raise ValueError(f"stim_gain must be finite and in [0, {max_gain}]")
        with self._lock:
            if self._armed:
                raise ValueError("disarm output before changing trigger settings")
            if stim_mode == "threshold_pulse" and self._controller == "none":
                raise ValueError("select a controller before enabling pulse output")
            if (stim_mode, float(gain)) != (self._stim_mode, self._stim_gain):
                self._generation += 1
                self._transition_pending = True
                self._armed = False
            self._stim_mode = stim_mode
            self._stim_gain = float(gain)
            if stim_mode == "off" or gain == 0:
                self._armed = False

    def set_armed(self, value: bool) -> None:
        with self._lock:
            if value:
                if self._fault:
                    raise ValueError("cannot arm stimulation while faulted")
                if not self._acquiring or self._mode != "closed-loop":
                    raise ValueError("start acquisition and closed-loop computation before arming")
                if self._controller == "none":
                    raise ValueError("select a controller before arming")
                if self._stim_mode == "off" or self._stim_gain <= 0:
                    raise ValueError("select a non-zero stimulation mode and gain before arming")
                if not self._controller_ready.get(self._controller, False):
                    raise ValueError(f"cannot arm stimulation while {self._controller} is unavailable")
                if self._transition_pending:
                    raise ValueError("wait for output drain to complete before arming")
                if not self.snapshot().output_ready:
                    raise ValueError("wait for the NI waveform to load before arming")
                settings_revision = self._settings_revisions.get(self._controller, 0)
                installed_revision = self._installed_settings_revisions.get(self._controller, 0)
                if installed_revision < settings_revision:
                    raise ValueError("wait for the selected controller settings to be applied before arming")
                if (controller_definition(self._controller).requires_calibration
                        and not self._controller_calibrated.get(self._controller, False)):
                    raise ValueError(f"cannot arm until {self._controller} baseline calibration is complete")
                if self._stim_gain > self._pulse_max_amplitude_v:
                    raise ValueError(f"pulse amplitude exceeds configured safety limit ({self._pulse_max_amplitude_v:.3f} V)")
            elif self._armed:
                self._generation += 1
                self._transition_pending = True
            self._armed = bool(value)

    def set_controller(self, controller: str) -> bool:
        if controller not in controller_ids():
            raise ValueError(f"controller must be one of {controller_ids()}")
        with self._lock:
            if self._armed:
                raise ValueError("disarm output before changing controller")
            if self._fault and controller != self._controller:
                raise ValueError("cannot switch controller while faulted")
            if not self._controller_ready.get(controller, False):
                raise ValueError(f"{controller} controller is not ready")
            if controller == self._controller:
                return False
            self._controller = controller
            self._stim_mode = "off" if controller == "none" else "threshold_pulse"
            self._armed = False
            self._generation += 1
            self._transition_pending = True
            return True

    def set_controller_ready(self, controller: str, ready: bool) -> None:
        if controller not in controller_ids():
            raise ValueError(f"controller {controller!r} is not registered")
        with self._lock:
            self._controller_ready[controller] = bool(ready)

    def set_controller_settings(self, controller: str, settings: dict[str, Any], prepared: Any) -> None:
        with self._lock:
            if self._armed:
                raise ValueError("disarm output before changing controller settings")
            if controller != self._controller:
                raise ValueError("settings can only be applied to the selected controller")
            old = self._controller_settings.get(controller, {})
            self._controller_settings[controller] = dict(settings)
            self._prepared_controllers[controller] = prepared
            revision = self._settings_revisions.get(controller, 0) + 1
            self._settings_revisions[controller] = revision
            self._prepared_settings_revisions[controller] = revision
            if old.get("band_hz") != settings.get("band_hz"):
                self._calibration_epoch += 1
                self._controller_calibrated[controller] = False
            self._generation += 1
            self._transition_pending = True
            self._armed = False

    def take_prepared_controller(self, controller: str, *, generation: Optional[int] = None
                                 ) -> tuple[Any, Optional[int]]:
        with self._lock:
            if generation is not None and (
                    generation != self._generation or self._transition_pending):
                return None, None
            prepared = self._prepared_controllers.pop(controller, None)
            revision = self._prepared_settings_revisions.pop(controller, None)
            return prepared, revision

    def mark_controller_settings_applied(self, controller: str, revision: Optional[int]) -> bool:
        """Record owner-thread installation of one immutable per-controller revision."""
        with self._lock:
            if revision is None:
                return False
            current = self._installed_settings_revisions.get(controller, 0)
            self._installed_settings_revisions[controller] = max(current, int(revision))
            return True

    def acknowledge_drain(self, generation: int) -> None:
        with self._lock:
            if generation == self._generation:
                self._transition_pending = False

    def begin_recoverable_drain(self) -> int:
        """Disarm and coalesce a source-discontinuity barrier into the current transaction."""
        with self._lock:
            if self._fault is not None:
                return self._generation
            self._armed = False
            if not self._transition_pending:
                self._generation += 1
                self._transition_pending = True
                self._calibration_epoch += 1
            for item in controller_definitions():
                if item.requires_calibration:
                    self._controller_calibrated[item.controller_id] = False
            return self._generation

    def set_pulse_threshold_std(self, value: float) -> None:
        if not math.isfinite(value) or not 0 < value <= 20:
            raise ValueError("pulse threshold must be finite and in (0, 20] standard deviations")
        with self._lock:
            if self._armed:
                raise ValueError("disarm output before changing controller settings")
            if value != self._pulse_threshold_std:
                self._generation += 1
                self._transition_pending = True
                self._armed = False
            self._pulse_threshold_std = float(value)

    def set_pulse_window_sec(self, value: float) -> None:
        if not math.isfinite(value) or not 1 <= value <= 120:
            raise ValueError("pulse baseline window must be finite and between 1 and 120 seconds")
        with self._lock:
            if self._armed:
                raise ValueError("disarm output before changing controller settings")
            if value != self._pulse_window_sec:
                self._generation += 1
                self._transition_pending = True
                self._armed = False
            self._pulse_window_sec = float(value)

    def set_pulse_polarity(self, value: str) -> None:
        if value not in {"absolute", "positive", "negative"}:
            raise ValueError("pulse polarity must be absolute, positive, or negative")
        with self._lock:
            if self._armed:
                raise ValueError("disarm output before changing controller settings")
            if value != self._pulse_polarity:
                self._generation += 1
                self._transition_pending = True
                self._armed = False
            self._pulse_polarity = value

    def set_channel_labels(self, labels: tuple[str, str]) -> tuple[str, str]:
        cleaned = tuple(str(label).strip() for label in labels)
        if len(cleaned) != 2 or any(not label for label in cleaned):
            raise ValueError("both channel names must be non-empty")
        if any(len(label) > 64 for label in cleaned):
            raise ValueError("channel names must be at most 64 characters")
        with self._lock:
            if self._recording:
                raise ValueError("stop recording before changing channel names")
            self._electrode_labels = cleaned
            return self._electrode_labels

    def set_analysis_channel(self, index: int) -> None:
        if index not in (0, 1):
            raise ValueError("analysis channel must be input 1 or input 2")
        with self._lock:
            if self._armed:
                raise ValueError("disarm output before changing the analysis channel")
            if index != self._analysis_channel_index:
                self._analysis_channel_index = int(index)
                self._calibration_epoch += 1
                for item in controller_definitions():
                    if item.requires_calibration:
                        self._controller_calibrated[item.controller_id] = False
                self._generation += 1
                self._transition_pending = True

    def begin_hardware_change(self) -> int:
        """Enter a drained open-loop boundary before changing acquisition hardware."""
        with self._lock:
            if self._recording:
                raise ValueError("stop recording before changing hardware settings")
            self._mode = "control"
            self._armed = False
            self._generation += 1
            # When acquisition is stopped there is no live AO queue to drain.
            self._transition_pending = self._acquiring
            self._calibration_epoch += 1
            for item in controller_definitions():
                if item.requires_calibration:
                    self._controller_calibrated[item.controller_id] = False
            return self._generation

    def commit_hardware_routing_change(self, generation: int) -> None:
        """Tell the DAQ owner to rebuild its tasks after a drained routing edit."""
        with self._lock:
            if generation != self._generation or self._transition_pending:
                raise RuntimeError("hardware change was not safely drained")
            self._hardware_revision += 1

    def input_scaling_changed(self) -> int:
        """Enter the same safe boundary before applying a live gain change."""
        return self.begin_hardware_change()

    def update_controller_calibration(self, controller: str, calibrated: bool, *,
                                      generation: Optional[int] = None,
                                      calibration_epoch: Optional[int] = None) -> bool:
        with self._lock:
            if controller_definition(controller).requires_calibration:
                if generation is not None and generation != self._generation:
                    return False
                if calibration_epoch is not None and calibration_epoch != self._calibration_epoch:
                    return False
                if generation is not None and controller != self._controller:
                    return False
                self._controller_calibrated[controller] = bool(calibrated)
                return True
            return False

    def invalidate_controller_calibration(self) -> None:
        """Clear cached controller readiness after a true source discontinuity."""
        with self._lock:
            for item in controller_definitions():
                if item.requires_calibration:
                    self._controller_calibrated[item.controller_id] = False

    def fault(self, message: str) -> None:
        with self._lock:
            self._fault = message
            self._mode = "control"
            self._acquiring = False
            self._armed = False

    def clear_fault(self) -> None:
        with self._lock:
            self._fault = None


@dataclass
class Telemetry:
    lock: threading.Lock = field(default_factory=threading.Lock)
    blocks: int = 0
    sample_index: int = 0
    ai_read_ms: float = 0.0
    esn_ms: float = 0.0
    ao_write_ms: float = 0.0
    block_ms: float = 0.0
    max_block_ms: float = 0.0
    late_blocks: int = 0
    safety_trips: int = 0
    logger_backlog: int = 0
    logger_high_water: int = 0
    last_heartbeat_ns: int = field(default_factory=time.perf_counter_ns)

    def update_block(self, *, sample_index: int, ai_ms: float, esn_ms: float, ao_ms: float, block_ms: float,
                     deadline_ms: float, logger_backlog: int) -> None:
        with self.lock:
            self.blocks += 1
            self.sample_index = sample_index
            self.ai_read_ms = ai_ms
            self.esn_ms = esn_ms
            self.ao_write_ms = ao_ms
            self.block_ms = block_ms
            self.max_block_ms = max(self.max_block_ms, block_ms)
            self.late_blocks += int(block_ms > deadline_ms)
            self.logger_backlog = logger_backlog
            self.logger_high_water = max(self.logger_high_water, logger_backlog)
            self.last_heartbeat_ns = time.perf_counter_ns()

    def trip(self) -> None:
        with self.lock:
            self.safety_trips += 1

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "blocks": self.blocks,
                "sample_index": self.sample_index,
                "ai_read_ms": self.ai_read_ms,
                "esn_ms": self.esn_ms,
                "ao_write_ms": self.ao_write_ms,
                "block_ms": self.block_ms,
                "max_block_ms": self.max_block_ms,
                "late_blocks": self.late_blocks,
                "safety_trips": self.safety_trips,
                "logger_backlog": self.logger_backlog,
                "logger_high_water": self.logger_high_water,
                "last_heartbeat_ns": self.last_heartbeat_ns,
            }


class EsnRuntime:
    """The only boundary that calls ESN code."""

    def __init__(self, artifact: Path, config: AppConfig) -> None:
        self.streamer: Any = None
        self.error: Optional[str] = None
        self.production_eligible = False
        try:
            from esn_bridge import EchoChamberEsnBridge

            self.streamer = EchoChamberEsnBridge.load(
                artifact,
                runtime_chunk_size=config.chunk_size,
                sample_rate=config.sample_rate,
                passthrough_dc_block_hz=config.passthrough_dc_block_hz,
                pulse_threshold_std=config.pulse_threshold_std,
                pulse_window_sec=config.pulse_window_sec,
                pulse_polarity=config.pulse_polarity,
                esn_backend=config.esn_backend,
                ao_command_gain_v_per_esn_unit=config.ao_command_gain_v_per_esn_unit,
            )
            expected = self.streamer.preferred_chunk_size
            if expected != config.chunk_size:
                LOG.info(
                    "ESN bridge adapting artifact chunk_size=%d to runtime chunk_size=%d",
                    expected,
                    config.chunk_size,
                )
            # Validate and warm the live instance before acquisition/watchdog
            # startup.  ReservoirPy's first call can perform several seconds of
            # lazy initialization; warming only a disposable probe leaves that
            # delay in the real-time path.
            output = np.asarray(
                self.streamer.process(np.zeros((2, config.chunk_size)), ctx_index=config.analysis_channel_index)
            )
            if output.shape != (1, config.chunk_size) or not np.all(np.isfinite(output)):
                raise ValueError(f"ESN self-test returned invalid output {output.shape}")
            self.streamer.reset()
            # Measure the live artifact, rather than guessing from its model
            # size.  This is run only at startup and state is reset afterward.
            probe = np.zeros((2, config.chunk_size), dtype=np.float64)
            timings_ms: list[float] = []
            for _ in range(20):
                started = time.perf_counter_ns()
                self.streamer.process(probe, ctx_index=config.analysis_channel_index)
                timings_ms.append((time.perf_counter_ns() - started) / 1e6)
            self.streamer.reset()
            deadline_ms = 1_000 * config.chunk_size / config.sample_rate
            LOG.info(
                "ESN timing benchmark: median=%.3f ms, p95=%.3f ms, block deadline=%.3f ms",
                float(np.median(timings_ms)), float(np.percentile(timings_ms, 95)), deadline_ms,
            )
            LOG.info("Pulse threshold configured at %.3f SD above a %.1f s rolling baseline", config.pulse_threshold_std, config.pulse_window_sec)
            if float(np.percentile(timings_ms, 95)) >= deadline_ms:
                LOG.warning(
                    "ESN timing benchmark exceeds the %.3f ms block deadline; "
                    "closed-loop output is not sustainable at this chunk size", deadline_ms,
                )
            self.streamer.configure(stim_mode="passthrough", stim_gain=1.0)
            artifact_object = getattr(self.streamer.streamer, "artifact", None)
            manifest = getattr(artifact_object, "manifest", {})
            self.production_eligible = bool(manifest.get("production_eligible", False))
            LOG.info("ESN artifact loaded and passed startup self-test")
        except Exception as exc:
            self.streamer = None
            self.error = f"{type(exc).__name__}: {exc}"
            LOG.error("ESN unavailable: %s", self.error)

    @property
    def ready(self) -> bool:
        return self.streamer is not None

    def configure(self, stim_mode: str, gain: float, pulse_threshold_std: float | None = None,
                  pulse_window_sec: float | None = None, pulse_polarity: str | None = None) -> None:
        if not self.streamer:
            raise RuntimeError(self.error or "ESN unavailable")
        self.streamer.configure(
            stim_mode=stim_mode,
            stim_gain=gain,
            pulse_threshold_std=pulse_threshold_std,
            pulse_window_sec=pulse_window_sec,
            pulse_polarity=pulse_polarity,
        )

    def reset(self) -> None:
        if self.streamer:
            self.streamer.reset()

    def process(self, data: np.ndarray, analysis_channel_index: int) -> np.ndarray:
        if not self.streamer:
            raise RuntimeError(self.error or "ESN unavailable")
        # The collaborator-owned ESN API retains its historical keyword. Keep
        # that vocabulary contained at this adapter boundary.
        output = np.asarray(self.streamer.process(data, ctx_index=analysis_channel_index), dtype=np.float64)
        if output.shape != (1, data.shape[1]):
            raise ValueError(f"ESN returned {output.shape}, expected {(1, data.shape[1])}")
        return output

    def diagnostics(self, samples: int) -> tuple[np.ndarray, float, float, bool]:
        """Return pre-stimulation model output and pulse-decision metrics."""
        if not self.streamer:
            return np.zeros((1, samples)), float("nan"), float("nan"), False
        return self.streamer.diagnostics(samples)


class StimulusSafetyAdapter:
    def __init__(self, config: SafetyConfig, sample_rate: int, *, digital_trigger: bool = False) -> None:
        self.config = config
        self.sample_rate = sample_rate
        self.digital_trigger = bool(digital_trigger)
        self.previous_v = 0.0
        self.area_history: deque[float] = deque(maxlen=max(1, int(config.area_window_s * sample_rate)))
        self.active_history: deque[int] = deque(maxlen=max(1, int(config.area_window_s * sample_rate)))
        self.area_sum_v_s = 0.0
        self.area_sum_compensation = 0.0
        self.active_count = 0
        self.consecutive_active = 0
        self.last_reason: Optional[str] = None

    def reset(self) -> None:
        self.previous_v = 0.0
        self.area_history.clear()
        self.active_history.clear()
        self.area_sum_v_s = 0.0
        self.area_sum_compensation = 0.0
        self.active_count = 0
        self.consecutive_active = 0
        self.last_reason = None

    def admit_pulse_tail(self, waveform_v: np.ndarray) -> tuple[np.ndarray, Optional[str]]:
        """Validate a fully synthesized pulse tail with the same rolling safety rules.

        This evaluates a copy of current safety history so it can reserve safe
        future output without advancing the live history ahead of the AO clock.
        """
        candidate = StimulusSafetyAdapter(
            self.config, self.sample_rate, digital_trigger=self.digital_trigger)
        candidate.previous_v = self.previous_v
        candidate.area_history = deque(self.area_history, maxlen=self.area_history.maxlen)
        candidate.active_history = deque(self.active_history, maxlen=self.active_history.maxlen)
        candidate.area_sum_v_s = self.area_sum_v_s
        candidate.area_sum_compensation = self.area_sum_compensation
        candidate.active_count = self.active_count
        candidate.consecutive_active = self.consecutive_active
        return candidate.process(np.asarray(waveform_v, dtype=np.float64))

    def process(self, raw: np.ndarray) -> tuple[np.ndarray, Optional[str]]:
        signal_v = np.asarray(raw, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(signal_v)):
            return self._trip(signal_v.size, "non-finite ESN output")

        command_limit = self.config.max_command_v
        if signal_v.size and (np.any(signal_v > command_limit) or np.any(signal_v < -command_limit)):
            signal_v = np.clip(signal_v, -command_limit, command_limit)
        if self.digital_trigger:
            safe = signal_v.copy()
            previous = float(safe[-1]) if safe.size else self.previous_v
        else:
            max_step = self.config.max_slew_v_per_s / self.sample_rate
            safe = np.empty_like(signal_v)
            previous = self.previous_v
            for index, value in enumerate(signal_v):
                delta = float(value) - previous
                if delta > max_step:
                    previous += max_step
                elif delta < -max_step:
                    previous -= max_step
                else:
                    previous = float(value)
                safe[index] = previous
        self.previous_v = float(safe[-1]) if safe.size else self.previous_v

        dt_s = 1.0 / self.sample_rate
        max_consecutive_active = self.consecutive_active
        for value in safe:
            area = float(value) * dt_s
            if len(self.area_history) == self.area_history.maxlen:
                self._accumulate_area(-self.area_history[0])
            self.area_history.append(area)
            self._accumulate_area(area)
            active = int(abs(float(value)) >= self.config.active_threshold_v)
            if len(self.active_history) == self.active_history.maxlen:
                self.active_count -= self.active_history[0]
            self.active_history.append(active)
            self.active_count += active
            self.consecutive_active = self.consecutive_active + 1 if active else 0
            max_consecutive_active = max(max_consecutive_active, self.consecutive_active)

        if not self.config.allow_sustained_output_for_dry_test:
            # The tolerance only makes the incremental rolling sum more
            # conservative at a floating-point boundary.
            area_tolerance = max(1e-15, abs(self.area_sum_v_s) * 8 * np.finfo(float).eps)
            if (not self.digital_trigger
                    and abs(self.area_sum_v_s) > self.config.max_abs_area_v_s - area_tolerance):
                return self._trip(safe.size, "net command area limit exceeded")
            if len(self.active_history) == self.active_history.maxlen and (
                self.active_count / len(self.active_history) > self.config.max_active_fraction
            ):
                return self._trip(safe.size, "stimulation duty-cycle limit exceeded")
            if max_consecutive_active > int(self.config.max_consecutive_active_s * self.sample_rate):
                return self._trip(safe.size, "continuous stimulation limit exceeded")

        self.last_reason = None
        return safe.reshape(1, -1), None

    def _accumulate_area(self, value: float) -> None:
        """Kahan-add one signed sample area to the rolling-window total."""
        adjusted = value - self.area_sum_compensation
        total = self.area_sum_v_s + adjusted
        self.area_sum_compensation = (total - self.area_sum_v_s) - adjusted
        self.area_sum_v_s = total

    def _trip(self, count: int, reason: str) -> tuple[np.ndarray, str]:
        self.last_reason = reason
        self.reset()
        self.last_reason = reason
        return np.zeros((1, count), dtype=np.float64), reason


@dataclass(frozen=True)
class RecordBlock:
    sample_index: int
    ao_target_sample_index: int
    ai: np.ndarray
    raw_esn: np.ndarray
    model_esn: np.ndarray
    pulse_threshold: np.ndarray
    pulse_peak: np.ndarray
    pulse_fired: np.ndarray
    safe_ao: np.ndarray
    actual_stim: Optional[np.ndarray]
    armed: bool
    mode_value: float
    ai_electrode_mV: Optional[np.ndarray] = None
    controller_id: str = "esn"
    config_generation: int = 0
    controller_diagnostics: Optional[dict[str, Any]] = None
    armed_settings_json: str = "{}"


@dataclass(frozen=True)
class SafetyAdmittedPulsePlan:
    """A complete pulse waveform approved by the shared output safety boundary."""

    pulse_id: str
    generation: int
    source_onset_sample_index: int
    target_onset_sample_index: int
    latest_sample_index: int
    waveform_v: np.ndarray


class H5Recorder:
    """Asynchronous, batched HDF5 recorder owned by one writer thread."""

    MAX_PENDING_ACTION_ROWS = 4096

    def __init__(self, config: AppConfig, metadata: dict[str, Any]) -> None:
        self.config = config
        self.metadata = metadata
        self.items: queue.Queue[Optional[RecordBlock]] = queue.Queue(maxsize=config.logger_queue_blocks)
        self._lock = threading.RLock()
        self._admission_lock = threading.Lock()
        self._error_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._shutdown_sentinel_sent = False
        self._recording_open = False
        self._submit_stats_lock = threading.Lock()
        self._submit_count = 0
        self._submit_wait_total_ns = 0
        self._submit_wait_max_ns = 0
        self._file: Optional[h5py.File] = None
        self._ai_dataset: Optional[h5py.Dataset] = None
        self._electrode_dataset: Optional[h5py.Dataset] = None
        self._ao_dataset: Optional[h5py.Dataset] = None
        self._actual_dataset: Optional[h5py.Dataset] = None
        self._diagnostics_dataset: Optional[h5py.Dataset] = None
        self._controller_dataset: Optional[h5py.Dataset] = None
        self._mode_dataset: Optional[h5py.Dataset] = None
        self._arming_dataset: Optional[h5py.Dataset] = None
        self._pulse_dataset: Optional[h5py.Dataset] = None
        self._gap_dataset: Optional[h5py.Dataset] = None
        self._data_path: Optional[Path] = None
        self._accepting = False
        self._error: Optional[str] = None
        self._committed_samples = 0
        self._last_source_end: Optional[int] = None
        self._last_mode: Optional[int] = None
        self._action_stage_lock = threading.Lock()
        self._pending_action_stages: list[tuple[int, int, str, str, float, str, str, int, int, int, int]] = []
        self._open_fault_zero_range: Optional[tuple[int, int, int, str, str]] = None
        self._action_stage_inflight_count = 0
        self._action_stage_flush_failed = False
        self._last_flush = time.monotonic()
        self._batch_samples = max(
            config.chunk_size,
            int(math.ceil(config.recorder_batch_s * config.sample_rate / config.chunk_size))
            * config.chunk_size,
        )
        self._thread = threading.Thread(target=self._writer_loop, name="hdf5-recorder", daemon=True)
        self._thread.start()

    @property
    def backlog(self) -> int:
        return self.items.qsize()

    @property
    def error(self) -> Optional[str]:
        with self._error_lock:
            return self._error

    def _latch_error(self, message: str) -> str:
        """Keep the first recorder failure without waiting for the HDF5 lock."""
        with self._error_lock:
            if self._error is None:
                self._error = message
            return self._error

    def _batch_commit_allowed(self) -> bool:
        """Linearize batch admission against asynchronous recorder errors.

        An error already latched rejects this batch. An error arriving after
        this short decision applies to later work; the lock is released before
        any HDF5 attribute write, so AO admission never waits on file I/O.
        """
        with self._error_lock:
            return self._error is None

    @staticmethod
    def safe_custom_name(value: Optional[str]) -> str:
        if value is None or not value.strip():
            return "echo"
        cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_-")
        cleaned = re.sub(r"_+", "_", cleaned)[:80].rstrip("_-")
        if not cleaned:
            raise ValueError("recording name must contain at least one letter or number")
        return cleaned

    def start(self, custom_name: Optional[str] = None) -> Path:
        with self._lock:
            if self._accepting or self._file:
                raise RuntimeError("recording is already active")
            self.config.record_dir.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            suffix = self.safe_custom_name(custom_name)
            self._data_path = self.config.record_dir / f"{stamp}_{suffix}.h5"
            if self._data_path.exists():
                try:
                    with h5py.File(self._data_path, "r") as existing:
                        is_echo_chamber = existing.attrs.get("schema") == "echo-chamber-recording"
                        committed = int(existing.attrs.get("committed_samples", self.config.sample_rate))
                except (OSError, ValueError, TypeError) as exc:
                    raise FileExistsError(
                        f"refusing to replace unrecognized recording: {self._data_path.name}"
                    ) from exc
                if not is_echo_chamber or committed >= self.config.sample_rate:
                    raise FileExistsError(
                        f"refusing to replace recording with at least one second of data: "
                        f"{self._data_path.name}"
                    )
                LOG.warning(
                    "Replacing premature same-second recording %s (%d committed samples)",
                    self._data_path.name, committed,
                )
                self._data_path.unlink()
            self._file = h5py.File(self._data_path, "x", libver="latest")
            meta = dict(self.metadata)
            finite_ao = meta.get("ao_scheduler") == "finite-on-demand"
            meta.update({
                "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "data_file": self._data_path.name,
                "format": "Echo Chamber HDF5 v6; armed-mode controller configuration events",
                "format_tag": H5_FORMAT_TAG,
                "ao_pipeline_delay_samples": None if finite_ao else self.config.ao_lead_samples,
                "ao_pipeline_delay_seconds": None if finite_ao else self.config.ao_lead_samples / self.config.sample_rate,
                "lfp_scaling": {
                    "formula": "electrode_mV = ai_raw_V * 1000 / amplifier_gain",
                    "amplifier_gain": list(self.config.amplifier_gain),
                    "electrode_labels": list(self.config.electrode_labels),
                },
            })
            string_type = h5py.string_dtype(encoding="utf-8")
            signals = self._file.create_group("signals")
            events = self._file.create_group("events")
            diagnostics = self._file.create_group("diagnostics")
            compression = {"compression": "gzip", "compression_opts": 1, "shuffle": True}
            self._ai_dataset = signals.create_dataset(
                "ai_raw_V", shape=(2, 0), maxshape=(2, None),
                chunks=(2, self._batch_samples), dtype=np.float32, **compression,
            )
            self._ai_dataset.attrs["channel_labels"] = np.asarray(
                self.config.electrode_labels, dtype=string_type
            )
            self._ai_dataset.attrs["unit"] = "V"
            self._electrode_dataset = signals.create_dataset(
                "electrode_mV", shape=(2, 0), maxshape=(2, None),
                chunks=(2, self._batch_samples), dtype=np.float32, **compression,
            )
            self._electrode_dataset.attrs["channel_labels"] = np.asarray(self.config.electrode_labels, dtype=string_type)
            self._electrode_dataset.attrs["channel_roles"] = np.asarray(
                ["input_1", "input_2"], dtype=string_type)
            regions = (self.config.source_channel_regions or tuple(
                label for label in self.config.electrode_labels))
            self._electrode_dataset.attrs["channel_regions"] = np.asarray(
                regions, dtype=string_type)
            self._electrode_dataset.attrs["unit"] = "mV"
            self._ao_dataset = signals.create_dataset(
                "ao_command_V", shape=(1, 0), maxshape=(1, None),
                chunks=(1, self._batch_samples), dtype=np.float32, **compression,
            )
            self._ao_dataset.attrs["unit"] = "V"
            if self.config.actual_stim_monitor_channel:
                self._actual_dataset = signals.create_dataset(
                    "actual_stim_monitor_V", shape=(1, 0), maxshape=(1, None),
                    chunks=(1, self._batch_samples), dtype=np.float32, **compression,
                )
                self._actual_dataset.attrs["unit"] = "V"
            diagnostic_dtype = np.dtype([
                ("sample_offset", "<u8"), ("ai_sample_index", "<u8"),
                ("ao_target_sample_index", "<u8"), ("sample_count", "<u4"),
                ("raw_esn_mean_V", "<f4"), ("raw_esn_min_V", "<f4"),
                ("raw_esn_max_V", "<f4"), ("model_esn_mean_mV", "<f4"),
                ("pulse_threshold_mV", "<f4"), ("pulse_peak_mV", "<f4"),
                ("armed", "u1"),
            ])
            self._diagnostics_dataset = diagnostics.create_dataset(
                "blocks", shape=(0,), maxshape=(None,), chunks=(max(1, self._batch_samples // self.config.chunk_size),),
                dtype=diagnostic_dtype, **compression,
            )
            controller_dtype = np.dtype([
                ("sample_offset", "<u8"), ("config_generation", "<u8"),
                ("controller_id", "S8"), ("ready", "u1"), ("calibrated", "u1"),
                ("envelope_mV", "<f4"), ("baseline_mean_mV", "<f4"),
                ("baseline_std_mV", "<f4"), ("z_score", "<f4"),
                ("target_z", "<f4"), ("error", "<f4"), ("output_rate_Hz", "<f4"),
                ("state_code", "u1"),
                ("feature_valid", "u1"), ("feature_eligible_sample_count", "<u4"),
                ("feature_recovery_samples", "<u4"),
                ("feature_recovery_remaining_samples", "<u4"),
                ("stimulated_sample_count", "<u4"),
                ("feature_invalid_sample_count", "<u4"),
                ("feature_recovery_reason", "S40"),
            ])
            self._controller_dataset = diagnostics.create_dataset(
                "controller_blocks", shape=(0,), maxshape=(None,), chunks=(128,),
                dtype=controller_dtype, **compression)
            events.create_dataset("action_stages", shape=(0,), maxshape=(None,), chunks=(128,),
                                  dtype=np.dtype([("request_id", "S32"), ("generation", "<u8"),
                                                  ("source_sample_index", "<u8"), ("latest_sample_index", "<u8"),
                                                  ("target_sample_index", "<u8"), ("sample_index", "<u8"),
                                                  ("range_end_sample_index", "<i8"),
                                                  ("stage", "S24"), ("controller", "S16"),
                                                  ("requested_rate_Hz", "<f4"), ("reason", "S96")]), **compression)
            self._mode_dataset = events.create_dataset(
                "mode_changes", shape=(0,), maxshape=(None,), chunks=(128,),
                dtype=np.dtype([("sample_offset", "<u8"), ("mode", "u1")]), **compression,
            )
            self._arming_dataset = events.create_dataset(
                "armed_controller_configs", shape=(0,), maxshape=(None,), chunks=(64,),
                dtype=np.dtype([
                    ("sample_offset", "<u8"), ("config_generation", "<u8"),
                    ("controller_id", "S16"), ("settings_json", "S4096"),
                ]), **compression,
            )
            self._pulse_dataset = events.create_dataset(
                "pulses", shape=(0,), maxshape=(None,), chunks=(128,),
                dtype=np.dtype([
                    ("sample_offset", "<u8"), ("ai_sample_index", "<u8"),
                    ("threshold_mV", "<f4"), ("peak_mV", "<f4"),
                ]), **compression,
            )
            self._gap_dataset = events.create_dataset(
                "sample_discontinuities", shape=(0,), maxshape=(None,), chunks=(64,),
                dtype=np.dtype([
                    ("sample_offset", "<u8"), ("expected_ai_sample_index", "<u8"),
                    ("actual_ai_sample_index", "<u8"),
                ]), **compression,
            )
            self._file.attrs["schema"] = "echo-chamber-recording"
            self._file.attrs["schema_version"] = 6
            self._file.attrs["format_tag"] = H5_FORMAT_TAG
            self._file.attrs["metadata_json"] = json.dumps(meta, default=str)
            self._file.attrs["sample_rate_hz"] = self.config.sample_rate
            self._file.attrs["first_ai_sample_index"] = np.uint64(0)
            self._file.attrs["committed_samples"] = 0
            # uint8 remains readable across older and newer HDF5/h5py versions.
            self._file.attrs["complete"] = np.uint8(0)
            self._file.flush()
            with self._error_lock:
                self._error = None
            self._committed_samples = 0
            self._last_source_end = None
            self._last_mode = None
            self._last_flush = time.monotonic()
            with self._action_stage_lock:
                self._pending_action_stages.clear()
                self._open_fault_zero_range = None
                self._action_stage_inflight_count = 0
            self._action_stage_flush_failed = False
            with self._admission_lock:
                self._recording_open = True
                self._accepting = True
            return self._data_path

    def set_electrode_labels(self, labels: tuple[str, str], *, analysis_channel_index: int | None = None) -> None:
        """Apply a UI assignment to the next recording's metadata."""
        with self._lock:
            if self._accepting or self._file:
                raise RuntimeError("cannot change recording labels while recording")
            updates: dict[str, Any] = {"electrode_labels": list(labels)}
            replace_updates: dict[str, Any] = {"electrode_labels": labels}
            if analysis_channel_index is not None:
                updates["analysis_channel_index"] = int(analysis_channel_index)
                replace_updates["analysis_channel_index"] = int(analysis_channel_index)
            self.metadata["configuration"] = dict(self.metadata["configuration"], **updates)
            self.config = dataclasses.replace(self.config, **replace_updates)

    def set_hardware_mapping(self, *, device: str, ai_channels: tuple[str, str],
                             ao_channel: str, amplifier_gain: tuple[float, float],
                             labels: tuple[str, str]) -> None:
        """Apply a pre-acquisition mapping to the next recording's metadata."""
        with self._lock:
            if self._accepting or self._file:
                raise RuntimeError("cannot change hardware mapping while recording")
            updates = {
                "device": device, "ai_channels": list(ai_channels), "ao_channel": ao_channel,
                "amplifier_gain": list(amplifier_gain), "electrode_labels": list(labels),
            }
            self.metadata["configuration"] = dict(self.metadata["configuration"], **updates)
            self.config = dataclasses.replace(
                self.config, device=device, ai_channels=ai_channels,
                ao_channel=ao_channel, amplifier_gain=amplifier_gain,
                electrode_labels=labels,
            )

    def set_amplifier_gain(self, gains: tuple[float, float]) -> None:
        with self._lock:
            if self._accepting or self._file:
                raise RuntimeError("cannot change amplifier gains while recording")
            self.metadata["configuration"] = dict(
                self.metadata["configuration"], amplifier_gain=list(gains))
            self.config = dataclasses.replace(self.config, amplifier_gain=gains)

    def submit(self, block: RecordBlock) -> None:
        started = time.perf_counter_ns()
        with self._admission_lock:
            waited = time.perf_counter_ns() - started
            if not self._accepting:
                return
            try:
                self.items.put_nowait(block)
            except queue.Full as exc:
                raise RuntimeError("recording queue overflow; raw data integrity cannot be guaranteed") from exc
        with self._submit_stats_lock:
            self._submit_count += 1
            self._submit_wait_total_ns += waited
            self._submit_wait_max_ns = max(self._submit_wait_max_ns, waited)

    def submit_wait_snapshot(self) -> dict[str, float | int]:
        with self._submit_stats_lock:
            count = self._submit_count
            total = self._submit_wait_total_ns
            maximum = self._submit_wait_max_ns
        return {"submissions": count, "total_wait_us": total / 1_000.0,
                "max_wait_us": maximum / 1_000.0,
                "mean_wait_us": total / max(1, count) / 1_000.0}

    def record_action_stage(self, *, sample_index: int, generation: int, stage: str,
                            controller: str, requested_rate_hz: float = 0.0, reason: str = "",
                            request_id: str = "", source_sample_index: Optional[int] = None,
                            latest_sample_index: Optional[int] = None,
                            target_sample_index: Optional[int] = None,
                            range_end_sample_index: Optional[int] = None) -> None:
        # Per-block signals and compact diagnostics are the normal timeline.
        # The event table is reserved for pulse lifecycle IDs, exceptional AO
        # outcomes, drain acknowledgements, and explicitly nonzero analog
        # outcomes. In particular, virtual clock ticks and routine zero writes
        # must not create one row per block.
        if stage in {"simulated_generated", "proposed"}:
            return
        if stage in {"ao_committed", "tail_preserved", "cancelled", "late"} and not request_id:
            return
        if stage == "zero_substituted" and not request_id and reason == "no current-generation command":
            return
        self._append_action_stage(sample_index=sample_index, generation=generation,
            stage=stage, controller=controller, requested_rate_hz=requested_rate_hz,
            reason=reason, request_id=request_id, source_sample_index=source_sample_index,
            latest_sample_index=latest_sample_index, target_sample_index=target_sample_index,
            range_end_sample_index=range_end_sample_index, require_accepting=True)

    def record_confirmed_fault_zero(self, *, sample_index: int, sample_count: int,
                                    generation: int, controller: str, reason: str) -> None:
        """Record a confirmed, pulse-free zero write as a bounded AO interval."""
        if sample_count <= 0:
            raise ValueError("confirmed fault-zero extent must be positive")
        start = int(sample_index)
        end = start + int(sample_count)
        with self._admission_lock:
            if not self._accepting:
                return
            with self._action_stage_lock:
                current = self._open_fault_zero_range
                if current is not None:
                    old_start, old_end, old_generation, old_controller, old_reason = current
                    if (old_end == start and old_generation == int(generation)
                            and old_controller == controller and old_reason == reason):
                        self._open_fault_zero_range = (
                            old_start, end, old_generation, old_controller, old_reason)
                        return
                    self._seal_fault_zero_locked()
                if self._pending_action_count_locked() >= self.MAX_PENDING_ACTION_ROWS:
                    self._latch_action_overflow_locked()
                    return
                self._open_fault_zero_range = (
                    start, end, int(generation), str(controller), str(reason))

    def _append_action_stage(self, *, sample_index: int, generation: int, stage: str,
                             controller: str, requested_rate_hz: float = 0.0, reason: str = "",
                             request_id: str = "", source_sample_index: Optional[int] = None,
                             latest_sample_index: Optional[int] = None,
                             target_sample_index: Optional[int] = None,
                             range_end_sample_index: Optional[int] = None,
                             require_accepting: bool = False,
                             raise_on_overflow: bool = False) -> None:
        """Append in admission order; queued RecordBlocks may append after stop begins."""
        with self._admission_lock:
            if require_accepting and not self._accepting:
                return
            with self._action_stage_lock:
                self._seal_fault_zero_locked()
                if self._pending_action_count_locked() >= self.MAX_PENDING_ACTION_ROWS:
                    self._latch_action_overflow_locked()
                    if raise_on_overflow:
                        raise RuntimeError(self.error or "recording action-stage limit exceeded")
                    return
                self._pending_action_stages.append((sample_index, generation, stage, controller,
                    requested_rate_hz, reason, request_id,
                    sample_index if source_sample_index is None else source_sample_index,
                    sample_index if latest_sample_index is None else latest_sample_index,
                    sample_index if target_sample_index is None else target_sample_index,
                    -1 if range_end_sample_index is None else int(range_end_sample_index)))

    def _pending_action_count_locked(self) -> int:
        return (len(self._pending_action_stages) + int(self._open_fault_zero_range is not None)
                + self._action_stage_inflight_count)

    def _seal_fault_zero_locked(self) -> None:
        """Move the open interval into insertion order; action-stage lock held."""
        current = self._open_fault_zero_range
        if current is None:
            return
        start, end, generation, controller, reason = current
        self._pending_action_stages.append((
            start, generation, "zero_substituted", controller, 0.0, reason, "",
            start, start, start, end,
        ))
        self._open_fault_zero_range = None

    def _latch_action_overflow_locked(self) -> None:
        self._accepting = False
        self._latch_error(
            f"recording writer failed: pending action-stage limit "
            f"({self.MAX_PENDING_ACTION_ROWS}) exceeded")

    def _flush_action_stages(self) -> None:
        if self._file is None:
            return
        # The producer lock orders admission with range sealing. HDF5 I/O is
        # performed only after both short metadata locks have been released.
        with self._admission_lock:
            with self._action_stage_lock:
                self._seal_fault_zero_locked()
                rows, self._pending_action_stages = self._pending_action_stages, []
                self._action_stage_inflight_count += len(rows)
        if rows:
            try:
                dataset = self._file["events/action_stages"]
                start = dataset.shape[0]
                dataset.resize(start + len(rows), axis=0)
                dataset[start:] = np.asarray([
                    (request_id.encode()[:32], generation, source, latest, target, sample, range_end,
                     stage.encode()[:24], controller.encode()[:16], rate, reason.encode()[:96])
                    for sample, generation, stage, controller, rate, reason, request_id, source, latest, target,
                        range_end in rows
                ], dtype=dataset.dtype)
            finally:
                with self._action_stage_lock:
                    self._action_stage_inflight_count -= len(rows)

    def stop_recording(self, timeout: float = 10.0) -> None:
        with self._admission_lock:
            has_recording = self._recording_open
            self._accepting = False
        if not has_recording:
            return
        deadline = time.monotonic() + timeout
        while self.items.unfinished_tasks:
            if not self._thread.is_alive():
                raise RuntimeError(self.error or "recording writer stopped before its queue drained")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"recording queue did not drain within {timeout:.1f}s "
                    f"({self.items.unfinished_tasks} item(s) remain)"
                )
            time.sleep(0.01)
        with self._lock:
            if self._file:
                self._file.attrs["committed_samples"] = self._committed_samples
                if not self._action_stage_flush_failed:
                    try:
                        self._flush_action_stages()
                    except Exception as exc:
                        self._action_stage_flush_failed = True
                        self._latch_error(f"recording writer failed: {type(exc).__name__}: {exc}")
                self._file.attrs["completed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
                self._file.attrs.modify("complete", np.uint8(self.error is None))
                self._file.flush()
                with contextlib.suppress(Exception):
                    os.fsync(self._file.id.get_vfd_handle())
                self._file.close()
                self._file = None
                self._ai_dataset = self._electrode_dataset = self._ao_dataset = self._actual_dataset = None
                self._diagnostics_dataset = self._mode_dataset = self._arming_dataset = None
                self._controller_dataset = None
                self._pulse_dataset = self._gap_dataset = None
        with self._admission_lock:
            self._recording_open = False
        if self.error:
            raise RuntimeError(self.error)

    def close(self) -> None:
        with self._close_lock:
            stop_error: Optional[BaseException] = None
            cleanup_errors: list[BaseException] = []
            try:
                self.stop_recording()
            except BaseException as exc:
                stop_error = exc

            if self._thread.is_alive() and not self._shutdown_sentinel_sent:
                deadline = time.monotonic() + 5.0
                while self._thread.is_alive() and not self._shutdown_sentinel_sent:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        cleanup_errors.append(
                            TimeoutError("recording writer queue did not accept shutdown sentinel within 5 seconds"))
                        break
                    try:
                        self.items.put(None, timeout=min(0.1, remaining))
                        self._shutdown_sentinel_sent = True
                    except queue.Full:
                        continue
            if self._thread.is_alive():
                self._thread.join(timeout=5.0)
                if self._thread.is_alive():
                    cleanup_errors.append(TimeoutError("recording writer did not stop within 5 seconds"))

            if not self._thread.is_alive() and self._file is not None:
                if stop_error is not None:
                    with self._lock:
                        self._latch_error(f"recording close failed: {type(stop_error).__name__}: {stop_error}")
                try:
                    self.stop_recording()
                except BaseException as exc:
                    if stop_error is None:
                        stop_error = exc
                    elif exc is not stop_error:
                        cleanup_errors.append(exc)

            if stop_error is not None:
                for cleanup_error in cleanup_errors:
                    stop_error.add_note(
                        f"recorder cleanup also failed: {type(cleanup_error).__name__}: {cleanup_error}")
                raise stop_error
            if cleanup_errors:
                first_cleanup_error = cleanup_errors[0]
                for cleanup_error in cleanup_errors[1:]:
                    first_cleanup_error.add_note(
                        f"recorder cleanup also failed: {type(cleanup_error).__name__}: {cleanup_error}")
                raise first_cleanup_error


    def _writer_loop(self) -> None:
        while True:
            try:
                first = self.items.get(timeout=max(0.001, self.config.recorder_batch_s))
            except queue.Empty:
                # Fault zero intervals can arrive without any further source
                # blocks after acquisition stops. Service them on the recorder
                # owner thread, never from the AO producer.
                try:
                    with self._lock:
                        if self._file is not None and not self._action_stage_flush_failed:
                            self._flush_action_stages()
                            if time.monotonic() - self._last_flush >= self.config.recorder_flush_s:
                                self._file.flush()
                                self._last_flush = time.monotonic()
                except Exception as exc:
                    self._action_stage_flush_failed = True
                    self._latch_error(f"recording writer failed: {type(exc).__name__}: {exc}")
                    with self._admission_lock:
                        self._accepting = False
                    LOG.exception("Recording event-only flush failed")
                continue
            if first is None:
                self.items.task_done()
                return
            failed = self.error is not None
            if failed:
                self.items.task_done()
                continue
            batch = [first]
            sample_count = first.ai.shape[1]
            deadline = time.monotonic() + self.config.recorder_batch_s
            closing = False
            while sample_count < self._batch_samples:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = self.items.get(timeout=remaining)
                except queue.Empty:
                    break
                if item is None:
                    closing = True
                    break
                batch.append(item)
                sample_count += item.ai.shape[1]
            try:
                with self._lock:
                    if self._file is None or self._ai_dataset is None or self._ao_dataset is None:
                        raise RuntimeError("recording file closed before queued blocks drained")
                    start = self._committed_samples
                    ai = np.hstack([item.ai for item in batch]).astype(np.float32, copy=False)
                    electrode = np.hstack([
                        item.ai_electrode_mV if item.ai_electrode_mV is not None else
                        item.ai * (1000.0 / np.asarray(self.config.amplifier_gain)[:, None])
                        for item in batch
                    ]).astype(np.float32, copy=False)
                    ao = np.hstack([item.safe_ao for item in batch]).astype(np.float32, copy=False)
                    stop = start + ai.shape[1]
                    self._ai_dataset.resize(stop, axis=1)
                    self._electrode_dataset.resize(stop, axis=1)
                    self._ao_dataset.resize(stop, axis=1)
                    self._ai_dataset[:, start:stop] = ai
                    self._electrode_dataset[:, start:stop] = electrode
                    self._ao_dataset[:, start:stop] = ao
                    if self._actual_dataset is not None:
                        actual = np.hstack([
                            item.actual_stim if item.actual_stim is not None
                            else np.full((1, item.ai.shape[1]), np.nan)
                            for item in batch
                        ]).astype(np.float32, copy=False)
                        self._actual_dataset.resize(stop, axis=1)
                        self._actual_dataset[:, start:stop] = actual
                    self._append_block_record_batch(batch, start)
                    try:
                        self._flush_action_stages()
                    except Exception:
                        self._action_stage_flush_failed = True
                        raise
                    if not self._batch_commit_allowed():
                        raise RuntimeError(self.error or "recording failed before batch commit")
                    self._file.attrs.modify("committed_samples", stop)
                    self._committed_samples = stop
                    if time.monotonic() - self._last_flush >= self.config.recorder_flush_s:
                        self._file.flush()
                        self._last_flush = time.monotonic()
            except Exception as exc:
                with self._lock:
                    message = f"recording writer failed: {type(exc).__name__}: {exc}"
                    if not self._action_stage_flush_failed:
                        try:
                            self._flush_action_stages()
                        except Exception as flush_exc:
                            self._action_stage_flush_failed = True
                            message += (
                                f"; action-stage flush also failed: "
                                f"{type(flush_exc).__name__}: {flush_exc}"
                            )
                    self._latch_error(message)
                with self._admission_lock:
                    self._accepting = False
                LOG.exception("Recording writer failed")
            finally:
                for _ in batch:
                    self.items.task_done()
                if closing:
                    self.items.task_done()
            if closing:
                return

    @staticmethod
    def _finite_mean(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.mean(finite)) if finite.size else math.nan

    @staticmethod
    def _finite_min(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.min(finite)) if finite.size else math.nan

    @staticmethod
    def _finite_max(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.max(finite)) if finite.size else math.nan

    @staticmethod
    def _append_records(dataset: h5py.Dataset, records: np.ndarray) -> None:
        if not records.size:
            return
        start = dataset.shape[0]
        dataset.resize(start + records.shape[0], axis=0)
        dataset[start:] = records

    def _append_block_records(self, item: RecordBlock, offset: int) -> tuple[
            Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], np.ndarray,
            np.ndarray, Optional[np.ndarray]]:
        """Prepare one block's ordered rows; the batch writer performs all HDF5 appends."""
        assert self._file is not None
        count = item.ai.shape[1]
        gap_record = None
        mode_record = None
        arming_record = None
        pulse_record = None
        if self._last_source_end is None:
            self._file.attrs.modify("first_ai_sample_index", np.uint64(item.sample_index))
        elif item.sample_index != self._last_source_end:
            gap_record = np.asarray(
                [(offset, self._last_source_end, item.sample_index)], dtype=self._gap_dataset.dtype
            )
        self._last_source_end = item.sample_index + count

        mode = int(item.mode_value)
        if mode != self._last_mode:
            mode_record = np.asarray([(offset, mode)], dtype=self._mode_dataset.dtype)
            if mode == 1:
                arming_record = np.asarray([(
                    offset, item.config_generation, item.controller_id.encode()[:16],
                    item.armed_settings_json.encode()[:4096],
                )], dtype=self._arming_dataset.dtype)
            self._last_mode = mode

        diagnostic = np.asarray([(
            offset, item.sample_index, item.ao_target_sample_index, count,
            self._finite_mean(item.raw_esn), self._finite_min(item.raw_esn),
            self._finite_max(item.raw_esn), self._finite_mean(item.model_esn),
            self._finite_mean(item.pulse_threshold), self._finite_mean(item.pulse_peak),
            int(item.armed),
        )], dtype=self._diagnostics_dataset.dtype)
        diag = item.controller_diagnostics or {}
        states = {"inactive": 0, "calibrating": 1, "active": 2, "armed": 3,
                  "latched": 4, "fault": 5}
        controller_record = np.asarray([(
            offset, item.config_generation, item.controller_id.encode()[:8],
            int(bool(diag.get("ready", item.controller_id == "esn"))),
            int(bool(diag.get("calibrated", item.controller_id == "esn"))),
            float(diag.get("envelope_mv", np.nan)), float(diag.get("baseline_mean_mv", np.nan)),
            float(diag.get("baseline_std_mv", np.nan)), float(diag.get("z_score", np.nan)),
            float(diag.get("target_z", np.nan)), float(diag.get("error", np.nan)),
            float(diag.get("output_rate_hz", diag.get("requested_rate_hz", np.nan))),
            states.get(str(diag.get("state", "inactive")), 0),
            int(bool(diag.get("feature_valid", True))),
            max(0, int(item.ai.shape[1]) - int(diag.get("feature_invalid_sample_count", 0))),
            int(diag.get("feature_recovery_samples", 0)),
            int(diag.get("feature_recovery_remaining_samples", 0)),
            int(diag.get("stimulated_sample_count", 0)),
            int(diag.get("feature_invalid_sample_count", 0)),
            (str(diag.get("reason", "")) if diag.get("reason") == "stimulus_feature_recovery" else "").encode()[:40],
        )], dtype=self._controller_dataset.dtype)
        for event in diag.get("pulse_events", ()):
            self._append_action_stage(
                sample_index=int(event.get("target_onset_sample_index", item.ao_target_sample_index)),
                generation=int(event.get("generation", item.config_generation)),
                stage=str(event.get("status", "proposed")), controller=item.controller_id,
                request_id=str(event.get("pulse_id", "")),
                source_sample_index=int(event.get("source_onset_sample_index", item.sample_index)),
                latest_sample_index=int(diag.get("latest_sample_index", item.sample_index)),
                target_sample_index=int(event.get("target_onset_sample_index", item.ao_target_sample_index)),
                reason="controller and actuator proposal; AO scheduler outcome follows",
                raise_on_overflow=True,
            )

        if np.any(item.pulse_fired > 0.5):
            pulse_record = np.asarray([(
                offset, item.sample_index,
                self._finite_mean(item.pulse_threshold), self._finite_mean(item.pulse_peak),
            )], dtype=self._pulse_dataset.dtype)
        return gap_record, mode_record, arming_record, diagnostic, controller_record, pulse_record

    def _append_block_record_batch(self, batch: list[RecordBlock], start: int) -> None:
        """Append each block-metadata dataset once, preserving source block order."""
        gaps: list[np.ndarray] = []
        modes: list[np.ndarray] = []
        arming_configs: list[np.ndarray] = []
        diagnostics: list[np.ndarray] = []
        controllers: list[np.ndarray] = []
        pulses: list[np.ndarray] = []
        offset = start
        for item in batch:
            gap, mode, arming, diagnostic, controller, pulse = self._append_block_records(item, offset)
            if gap is not None:
                gaps.append(gap)
            if mode is not None:
                modes.append(mode)
            if arming is not None:
                arming_configs.append(arming)
            diagnostics.append(diagnostic)
            controllers.append(controller)
            if pulse is not None:
                pulses.append(pulse)
            offset += item.ai.shape[1]
        for dataset, rows in (
            (self._gap_dataset, gaps), (self._mode_dataset, modes),
            (self._arming_dataset, arming_configs),
            (self._diagnostics_dataset, diagnostics), (self._controller_dataset, controllers),
            (self._pulse_dataset, pulses),
        ):
            if rows:
                self._append_records(dataset, np.concatenate(rows, axis=0))


def record_sparse_ao_outcome(recorder: Optional[H5Recorder], *, sample_index: int,
                             generation: int, stage: str, controller: str,
                             waveform: Optional[np.ndarray] = None,
                             events: tuple[Any, ...] = (), reason: str = "",
                             confirmed_zero_sample_count: int = 0) -> None:
    """Persist pulse-ID outcomes and exceptional/nonzero analog outcomes only."""
    if recorder is None:
        return
    pulse_events = tuple(events)
    fault_zero_reasons = {
        "faulted AO refill committed as safe zero",
        "faulted refill was written as safe zero",
    }
    if pulse_events:
        for event in pulse_events:
            recorder.record_action_stage(
                sample_index=int(event.target_onset_sample_index), generation=int(event.generation),
                stage=stage, controller=controller, request_id=str(event.pulse_id),
                source_sample_index=int(event.source_onset_sample_index),
                latest_sample_index=int(event.latest_sample_index),
                target_sample_index=int(event.target_onset_sample_index), reason=reason,
            )
        return
    nonzero = waveform is not None and bool(np.any(np.asarray(waveform) != 0.0))
    if nonzero:
        accepted = stage in {"ao_committed", "tail_preserved", "analog_accepted"}
        recorder.record_action_stage(
            sample_index=sample_index, generation=generation,
            stage="analog_accepted" if accepted else "analog_rejected",
            controller=controller, reason=reason,
        )
    elif (stage == "zero_substituted" and not pulse_events
          and reason in fault_zero_reasons and confirmed_zero_sample_count > 0):
        # The caller may pass an extent only after a successful full write of
        # known-zero samples. A missing waveform or a short/unknown NI write is
        # not sufficient evidence to manufacture a committed AO range.
        record_range = getattr(recorder, "record_confirmed_fault_zero", None)
        if callable(record_range):
            record_range(
                sample_index=sample_index, sample_count=confirmed_zero_sample_count,
                generation=generation, controller=controller, reason=reason,
            )
        else:
            # Lightweight recorder adapters retain the same explicit range
            # evidence; only H5Recorder coalesces adjacent rows in memory.
            recorder.record_action_stage(
                sample_index=sample_index, generation=generation, stage=stage,
                controller=controller, reason=reason,
                range_end_sample_index=sample_index + confirmed_zero_sample_count,
            )
    elif stage == "zero_substituted":
        recorder.record_action_stage(
            sample_index=sample_index, generation=generation, stage=stage,
            controller=controller, reason=reason,
        )


def record_drain_ack(recorder: Optional[H5Recorder], *, sample_index: int,
                     generation: int, controller: str, end_sample: int) -> None:
    if recorder is not None:
        recorder.record_action_stage(
            sample_index=sample_index, generation=generation,
            stage="drain_acknowledged", controller=controller,
            target_sample_index=end_sample,
            reason="generated AO counter reached preserved output end and committed zero barrier",
        )


class UiHub:
    def __init__(self, queue_size: int) -> None:
        self.queue_size = queue_size
        self._clients: set[asyncio.Queue[str]] = set()
        self._latest: Optional[str] = None

    def subscribe(self) -> asyncio.Queue[str]:
        client: asyncio.Queue[str] = asyncio.Queue(maxsize=self.queue_size)
        self._clients.add(client)
        if self._latest is not None:
            client.put_nowait(self._latest)
        return client

    def unsubscribe(self, client: asyncio.Queue[str]) -> None:
        self._clients.discard(client)

    def publish(self, packet: str) -> None:
        self._latest = packet
        for client in tuple(self._clients):
            if client.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    client.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                client.put_nowait(packet)


def ui_series(values: np.ndarray, downsample: int) -> list[list[float | None]]:
    """JSON-safe display data: non-finite values become browser nulls."""
    display = np.asarray(values, dtype=np.float64)[:, ::downsample]
    return [
        [float(value) if np.isfinite(value) else None for value in row]
        for row in display
    ]


class UiDisplayRing:
    """Fixed-size, globally decimated display-only sample window."""

    def __init__(self, capacity_points: int) -> None:
        self.capacity = max(1, int(capacity_points))
        self.sample_indices = np.empty(self.capacity, dtype=np.uint64)
        self.ai = np.empty((2, self.capacity), dtype=np.float64)
        self.ao = np.empty((1, self.capacity), dtype=np.float64)
        self.preview = np.empty((1, self.capacity), dtype=np.float64)
        self.threshold = np.empty((1, self.capacity), dtype=np.float64)
        self.next_write = 0
        self.count = 0
        self.last_source_index: Optional[int] = None
        self.emitted_through: Optional[int] = None

    def _chronological(self, values: np.ndarray) -> np.ndarray:
        start = (self.next_write - self.count) % self.capacity
        output = np.empty((*values.shape[:-1], self.count), dtype=values.dtype)
        first_count = min(self.count, self.capacity - start)
        output[..., :first_count] = values[..., start:start + first_count]
        if first_count < self.count:
            output[..., first_count:] = values[..., :self.count - first_count]
        return output

    def pending_count(self) -> int:
        if not self.count:
            return 0
        indices = self._chronological(self.sample_indices)
        return int(np.count_nonzero(
            indices > (-1 if self.emitted_through is None else self.emitted_through)
        ))

    def clear(self) -> int:
        pending = self.pending_count()
        self.next_write = 0
        self.count = 0
        self.last_source_index = None
        self.emitted_through = None
        return pending

    def append(self, first_sample_index: int, ai: np.ndarray, ao: np.ndarray,
               preview: np.ndarray, threshold: np.ndarray, step: int) -> int:
        sample_count = ai.shape[1]
        if sample_count == 0:
            return 0
        source_indices = np.arange(first_sample_index, first_sample_index + sample_count,
                                   dtype=np.uint64)
        if self.last_source_index is not None:
            source_indices = source_indices[source_indices > self.last_source_index]
        self.last_source_index = int(first_sample_index + sample_count - 1)
        if not source_indices.size:
            return 0
        offsets = source_indices.astype(np.int64) - int(first_sample_index)
        selected = (source_indices % max(1, int(step))) == 0
        source_indices = source_indices[selected]
        offsets = offsets[selected]
        if not source_indices.size:
            return 0

        values = (
            source_indices,
            np.asarray(ai, dtype=np.float64)[:, offsets],
            np.asarray(ao, dtype=np.float64)[:, offsets],
            np.asarray(preview, dtype=np.float64)[:, offsets],
            np.asarray(threshold, dtype=np.float64)[:, offsets],
        )
        old_pending = self.pending_count()
        point_count = int(source_indices.size)
        dropped = 0
        if point_count >= self.capacity:
            dropped = old_pending + point_count - self.capacity
            source_indices = values[0][-self.capacity:]
            arrays = [value[..., -self.capacity:] for value in values[1:]]
            self.sample_indices[:] = source_indices
            self.ai[:] = arrays[0]
            self.ao[:] = arrays[1]
            self.preview[:] = arrays[2]
            self.threshold[:] = arrays[3]
            self.count = self.capacity
            self.next_write = 0
            return dropped

        overflow = max(0, self.count + point_count - self.capacity)
        if overflow:
            indices = self._chronological(self.sample_indices)
            dropped += int(np.count_nonzero(
                indices[:overflow] > (-1 if self.emitted_through is None else self.emitted_through)
            ))
            self.count -= overflow

        first_count = min(point_count, self.capacity - self.next_write)
        second_count = point_count - first_count
        self.sample_indices[self.next_write:self.next_write + first_count] = values[0][:first_count]
        self.ai[:, self.next_write:self.next_write + first_count] = values[1][:, :first_count]
        self.ao[:, self.next_write:self.next_write + first_count] = values[2][:, :first_count]
        self.preview[:, self.next_write:self.next_write + first_count] = values[3][:, :first_count]
        self.threshold[:, self.next_write:self.next_write + first_count] = values[4][:, :first_count]
        if second_count:
            self.sample_indices[:second_count] = values[0][first_count:]
            self.ai[:, :second_count] = values[1][:, first_count:]
            self.ao[:, :second_count] = values[2][:, first_count:]
            self.preview[:, :second_count] = values[3][:, first_count:]
            self.threshold[:, :second_count] = values[4][:, first_count:]
        self.next_write = (self.next_write + point_count) % self.capacity
        self.count += point_count
        return dropped

    def take_new_points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        indices = self._chronological(self.sample_indices)
        ai = self._chronological(self.ai)
        ao = self._chronological(self.ao)
        preview = self._chronological(self.preview)
        threshold = self._chronological(self.threshold)
        if self.emitted_through is not None and indices.size:
            new = indices > self.emitted_through
            indices, ai, ao, preview, threshold = (
                indices[new], ai[:, new], ao[:, new], preview[:, new], threshold[:, new]
            )
        return indices.copy(), ai.copy(), ao.copy(), preview.copy(), threshold.copy()

    def mark_emitted(self, sample_indices: np.ndarray) -> None:
        if sample_indices.size:
            self.emitted_through = int(sample_indices[-1])


def json_safe(value: Any) -> Any:
    """Convert runtime diagnostics to strict JSON without leaking NaN/Infinity."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return json_safe(value.item())
        if value.dtype.kind in "biu":
            return value.tolist()
        if value.dtype.kind == "f":
            finite = np.isfinite(value)
            if finite.all():
                return value.tolist()
            safe = value.astype(object, copy=True)
            safe[~finite] = None
            return safe.tolist()
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


class ProcessingCore:
    def __init__(self, config: AppConfig, state: RuntimeState, esn: EsnRuntime, recorder: H5Recorder,
                 hub: UiHub, event_loop: asyncio.AbstractEventLoop, telemetry: Telemetry) -> None:
        self.config = config
        self.state = state
        self.esn = esn
        self.recorder = recorder
        self.hub = hub
        self.event_loop = event_loop
        self.telemetry = telemetry
        self.safety = StimulusSafetyAdapter(
            config.safety, config.sample_rate, digital_trigger=True)
        self.sample_index = 0
        self._ui_input_signature: tuple[Any, ...] = ()
        self.last_ui_ns = time.perf_counter_ns()
        self._last_esn_config: Optional[tuple[str, float, float, float, str]] = None
        # ESN/filter state belongs exclusively to the DAQ thread.  UI commands
        # only change RuntimeState; transitions are applied here at a block
        # boundary so reset() can never race process_chunk().
        self._active_mode = "control"
        initial_state = state.snapshot()
        self.controllers: dict[str, Any] = {}
        settings = config.controller_settings
        for definition in controller_definitions():
            name = definition.controller_id
            if definition.constructor == "none":
                continue
            try:
                if definition.constructor == "esn_bridge":
                    if not esn.ready:
                        state.set_controller_ready(name, False)
                        continue
                    controller = EsnController(esn.streamer)
                else:
                    controller = build_controller(name, config.sample_rate, settings.get(name, {}))
                self.controllers[name] = controller
                state.set_controller_ready(name, True)
            except Exception as exc:
                state.set_controller_ready(name, False)
                LOG.error("Controller %s unavailable: %s: %s", name, type(exc).__name__, exc)
        warm_input = ControllerInput(
            samples_mv=np.zeros((2, config.chunk_size), dtype=np.float64),
            first_sample_index=0, sample_rate_hz=config.sample_rate, analysis_channel_index=initial_state.analysis_channel_index,
            validity_mask=np.ones(config.chunk_size, dtype=bool),
            stimulated_mask=np.zeros(config.chunk_size, dtype=bool),
            channel_labels=initial_state.electrode_labels,
            roles=("input_1", "input_2"),
            latest_sample_index=config.chunk_size - 1, region="input", generation=-1,
            feedback=ActuatorFeedback(False, "warm-up", armed=False),
        )
        for name, controller in list(self.controllers.items()):
            if controller_definition(name).constructor != "sample_rate":
                continue
            try:
                controller.step(warm_input)
                controller.reset(keep_calibration=False)
            except Exception as exc:
                self.controllers.pop(name, None)
                state.set_controller_ready(name, False)
                LOG.error("Controller %s failed startup validation: %s: %s",
                          name, type(exc).__name__, exc)
        self.controller_config = settings.get(config.controller, {})
        self.actuator = PulseActuator(
            pulse_duration_ms=initial_state.trigger_duration_ms,
            refractory_s=initial_state.trigger_refractory_s,
            polarity=initial_state.trigger_polarity,
        )
        self.preview_actuator = PulseActuator(
            pulse_duration_ms=initial_state.trigger_duration_ms,
            refractory_s=initial_state.trigger_refractory_s,
            polarity=initial_state.trigger_polarity,
        )
        self._output_settings_signature = (
            initial_state.trigger_duration_ms, initial_state.trigger_polarity,
            initial_state.trigger_refractory_s,
        )
        self._last_source_end: Optional[int] = None
        self._feedback = ActuatorFeedback(True, "initial", armed=False)
        self._last_controller_generation = -1
        self._last_diagnostics: dict[str, Any] = {}
        self._recording_settings_cache: tuple[StateSnapshot, str] | None = None
        self._stimulated_intervals: list[tuple[int, int]] = []
        self._active_controller = initial_state.controller
        self._feature_signature: Optional[tuple[Any, ...]] = None
        self._source_interpretation_signature: Optional[tuple[Any, ...]] = None
        self._observed_calibration_epoch: Optional[int] = None
        self._nonfinite_input_active = False
        self._actuator_lock = threading.RLock()
        self._last_pulse_events: tuple[Any, ...] = ()
        self._last_admitted_pulse_plans: tuple[SafetyAdmittedPulsePlan, ...] = ()
        self._actuator_commits: queue.SimpleQueue[tuple[str, int]] = queue.SimpleQueue()
        self._pulse_ao_outcomes: queue.Queue[PulseAoOutcome] = queue.Queue(maxsize=512)
        self._ao_feedback: queue.SimpleQueue[tuple[int, bool, str]] = queue.SimpleQueue()
        self._local_account_sink: Any = None
        self.last_processed_generation = state.snapshot().generation

    @property
    def last_pulse_events(self) -> tuple[Any, ...]:
        return self._last_pulse_events

    @property
    def last_admitted_pulse_plans(self) -> tuple[SafetyAdmittedPulsePlan, ...]:
        return self._last_admitted_pulse_plans

    @staticmethod
    def _envelope_feature_signature(controller: Any) -> Optional[tuple[Any, ...]]:
        envelope = getattr(controller, "envelope", None)
        if envelope is None:
            return None
        return (float(envelope.fs), tuple(float(value) for value in envelope.band_hz),
                int(envelope.window))

    def _invalidate_cached_controller_calibration(self) -> None:
        for name in controller_ids():
            if not controller_definition(name).requires_calibration:
                continue
            controller = self.controllers.get(name)
            if controller is not None:
                controller.reset(keep_calibration=False)
        self.state.invalidate_controller_calibration()

    def _age_safety_zeros(self, sample_count: int) -> None:
        """Age a long source gap with only the finite safety-memory horizon."""
        if sample_count <= 0:
            return
        step = self.safety.config.max_slew_v_per_s / self.config.sample_rate
        slew_samples = (int(math.ceil(abs(self.safety.previous_v) / step)) if step > 0 else 0)
        horizon = max(self.safety.area_history.maxlen, slew_samples, 1)
        bounded = min(int(sample_count), horizon)
        self.safety.process(np.zeros(bounded, dtype=np.float64))

    def _settle_source_gap(self, first_sample_index: int, end_sample_index: int) -> None:
        """Account committed plan overlap once, with bounded zero aging around it."""
        if end_sample_index <= first_sample_index:
            return
        with self._actuator_lock:
            finalized = self.actuator.limit_accounting_to_committed()
            pieces = self.actuator.account_source_interval(
                first_sample_index, end_sample_index - first_sample_index, committed_only=True)
        cursor = first_sample_index
        accounted: dict[str, int] = {}
        for position, waveform, _pulse_id in pieces:
            if position > cursor:
                self._age_safety_zeros(position - cursor)
            _, reason = self.safety.process(waveform)
            if reason:
                self.state.fault(f"stimulation safety trip while settling source gap: {reason}")
            accounted[_pulse_id] = position + waveform.size
            cursor = position + waveform.size
        if cursor < end_sample_index:
            self._age_safety_zeros(end_sample_index - cursor)
        finalized_by_id = {pulse_id: (watermark, final_end)
                           for pulse_id, watermark, final_end in finalized}
        for pulse_id, watermark in accounted.items():
            self._publish_local_account(
                pulse_id, watermark, finalized_by_id.get(pulse_id, (watermark, None))[1])
        for pulse_id, (watermark, final_end) in finalized_by_id.items():
            self._publish_local_account(pulse_id, accounted.get(pulse_id, watermark), final_end)
        with self._actuator_lock:
            self.actuator.retire_accounted()

    def commit_actuator_event(self, pulse_id: str, samples: int) -> None:
        self._actuator_commits.put((pulse_id, samples))

    def enqueue_ao_outcome(self, outcome: PulseAoOutcome) -> None:
        """Queue scheduler facts for processing-thread application; never waits on AO I/O."""
        try:
            self._pulse_ao_outcomes.put_nowait(outcome)
        except queue.Full:
            self.state.fault("AO pulse-outcome queue overflow")

    def _drain_ao_notifications(self, snapshot: StateSnapshot) -> int:
        """Apply queued AO facts on the core owner without advancing source time."""
        drained = 0
        while True:
            try:
                outcome = self._pulse_ao_outcomes.get_nowait()
            except queue.Empty:
                break
            with self._actuator_lock:
                self.actuator.apply_ao_outcome(outcome)
            self._record_pulse_outcome(outcome)
            drained += 1
        while True:
            try:
                self._actuator_commits.get_nowait()
            except queue.Empty:
                break
            # Legacy commit callbacks are observational only. Typed AO range
            # outcomes remain the sole commitment authority.
        while True:
            try:
                feedback_generation, accepted, reason = self._ao_feedback.get_nowait()
            except queue.Empty:
                break
            if feedback_generation == snapshot.generation:
                self._feedback = ActuatorFeedback(accepted, reason, applied_rate_hz=None,
                                                  armed=snapshot.armed)
                drained += 1
        return drained

    def drain_ao_notifications(self) -> int:
        """Flush queued scheduler facts without making a synthetic source block.

        Call from the processing/core owner after the AO scheduler has stopped
        producing notifications and before closing the recorder. This applies
        actuator outcomes and writes their sparse audit rows only; it does not
        run a controller, update safety history, or advance the source index.
        """
        return self._drain_ao_notifications(self.state.snapshot())

    def record_ao_outcome(self, generation: int, accepted: bool, reason: str) -> None:
        self._ao_feedback.put((generation, accepted, reason))

    def set_local_account_sink(self, sink: Any) -> None:
        """Bind a scheduler enqueue function for cumulative source watermarks."""
        self._local_account_sink = sink

    def _publish_local_account(self, pulse_id: str, accounted_until: int,
                               finalized_end: int | None = None) -> None:
        sink = self._local_account_sink
        if sink is not None:
            sink(pulse_id, int(accounted_until),
                 None if finalized_end is None else int(finalized_end))

    def _record_pulse_outcome(self, outcome: PulseAoOutcome) -> None:
        if self.recorder is None:
            return
        stage = {"reserved": "ao_reserved", "committed": "ao_commit",
                 "cancelled": "ao_cancelled", "write_unknown": "ao_write_unknown"}[outcome.status]
        self.recorder.record_action_stage(
            sample_index=outcome.start_sample_index, generation=outcome.generation,
            stage=stage, controller=outcome.controller_id or "unknown",
            request_id=outcome.pulse_id,
            source_sample_index=outcome.source_onset_sample_index,
            latest_sample_index=outcome.latest_sample_index,
            target_sample_index=outcome.target_onset_sample_index,
            range_end_sample_index=outcome.end_sample_index,
            reason=outcome.reason or f"AO range [{outcome.start_sample_index}, {outcome.end_sample_index})",
        )

    def process(
        self,
        all_ai: np.ndarray,
        *,
        sample_index: Optional[int] = None,
        ao_target_sample_index: Optional[int] = None,
        input_is_electrode_mV: bool = False,
        raw_ai_V: Optional[np.ndarray] = None,
        input_roles: Optional[tuple[str, str]] = None,
        input_labels: Optional[tuple[str, str]] = None,
        input_analysis_channel_index: Optional[int] = None,
        finite_ao: bool = False,
        submit_pulse: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, float, Optional[str]]:
        snapshot = self.state.snapshot()
        self.last_processed_generation = snapshot.generation
        # Each submitted AO command owns only events proposed by this exact
        # processing block. A transition/paused block must never carry a prior
        # block's event metadata under the new generation.
        self._last_pulse_events = ()
        self._last_admitted_pulse_plans = ()
        actuator_plans: tuple[PulsePlan, ...] = ()
        self._drain_ao_notifications(snapshot)
        source_sample_index = self.sample_index if sample_index is None else int(sample_index)
        self.sample_index = source_sample_index
        command_target_index = (
            source_sample_index if ao_target_sample_index is None else int(ao_target_sample_index)
        )
        input_analysis_channel = snapshot.analysis_channel_index if input_analysis_channel_index is None else int(input_analysis_channel_index)
        labels = tuple(input_labels or snapshot.electrode_labels)
        roles = tuple(input_roles or ("input_1", "input_2"))
        source_interpretation_signature = (
            float(self.config.sample_rate), input_analysis_channel, labels, roles,
            "electrode_mV" if input_is_electrode_mV else "ni_ai_raw_V",
            () if input_is_electrode_mV else tuple(float(gain) for gain in self.config.amplifier_gain),
        )
        lfp = np.asarray(all_ai[:2], dtype=np.float64)
        electrode_lfp_mv = lfp.copy() if input_is_electrode_mV else lfp * (
            1_000.0 / np.asarray(self.config.amplifier_gain, dtype=np.float64)
        ).reshape(2, 1)
        block_end = source_sample_index + electrode_lfp_mv.shape[1]
        if (snapshot.acquiring and self._last_source_end is not None
                and source_sample_index < self._last_source_end):
            raise ValueError("out-of-order source block would rewind safety history")
        self._stimulated_intervals = [(a, b) for a, b in self._stimulated_intervals if b > source_sample_index]
        stimulated = np.zeros(electrode_lfp_mv.shape[1], dtype=bool)
        for start, stop in self._stimulated_intervals:
            lo, hi = max(start, source_sample_index), min(stop, block_end)
            if lo < hi:
                stimulated[lo-source_sample_index:hi-source_sample_index] = True
        source_context_changed = bool(
            snapshot.acquiring and self._source_interpretation_signature is not None
            and source_interpretation_signature != self._source_interpretation_signature
        )
        source_gap = (snapshot.acquiring and self._last_source_end is not None
                      and source_sample_index != self._last_source_end)
        invalid_source_sample = (snapshot.acquiring and np.any(
            ~np.isfinite(electrode_lfp_mv).all(axis=0)
        ))
        invalid_source_edge = bool(invalid_source_sample and not self._nonfinite_input_active)
        if snapshot.acquiring:
            self._nonfinite_input_active = bool(invalid_source_sample)
        calibration_epoch_changed = bool(
            snapshot.acquiring and self._observed_calibration_epoch is not None
            and snapshot.calibration_epoch != self._observed_calibration_epoch
        )
        discontinuity = bool(source_context_changed or source_gap or invalid_source_edge
                             or calibration_epoch_changed)
        if discontinuity:
            self.state.begin_recoverable_drain()
            self._invalidate_cached_controller_calibration()
            self.esn.reset()
            self._last_esn_config = None
            with self._actuator_lock:
                self.actuator.disarm()
            if source_gap:
                self._settle_source_gap(self._last_source_end, source_sample_index)
            # The current block belongs to the new generation and observes the
            # recoverable drain. It must not calibrate against the discontinuity.
            snapshot = self.state.snapshot()
            self.last_processed_generation = snapshot.generation
        feature_signature = (
            *source_interpretation_signature, int(snapshot.calibration_epoch),
        )
        recording_ai = np.asarray(raw_ai_V, dtype=np.float64) if raw_ai_V is not None else (
            lfp if not input_is_electrode_mV else np.full_like(lfp, np.nan)
        )
        actual_stim = np.asarray(all_ai[2:3], dtype=np.float64) if all_ai.shape[0] > 2 else None
        raw = np.zeros((1, self.config.chunk_size), dtype=np.float64)
        model_esn = np.full((1, self.config.chunk_size), np.nan)
        pulse_threshold = np.full((1, self.config.chunk_size), np.nan)
        pulse_peak = np.full((1, self.config.chunk_size), np.nan)
        pulse_fired = np.zeros((1, self.config.chunk_size), dtype=np.float64)
        esn_ms = 0.0
        safety_reason: Optional[str] = None

        if snapshot.mode != self._active_mode:
            self.esn.reset()
            self._last_esn_config = None
            self._active_mode = snapshot.mode

        if snapshot.generation != self._last_controller_generation and not snapshot.transition_pending:
            output_signature = (snapshot.trigger_duration_ms, snapshot.trigger_polarity,
                                snapshot.trigger_refractory_s)
            if output_signature != self._output_settings_signature:
                self.actuator = PulseActuator(
                    pulse_duration_ms=snapshot.trigger_duration_ms,
                    refractory_s=snapshot.trigger_refractory_s,
                    polarity=snapshot.trigger_polarity,
                )
                self.preview_actuator = PulseActuator(
                    pulse_duration_ms=snapshot.trigger_duration_ms,
                    refractory_s=snapshot.trigger_refractory_s,
                    polarity=snapshot.trigger_polarity,
                )
                self._output_settings_signature = output_signature
            feature_changed = feature_signature != self._feature_signature
            outgoing = self.controllers.get(self._active_controller)
            for name, controller in self.controllers.items():
                if name == snapshot.controller:
                    continue
                controller.drain()
            prepared, prepared_revision = self.state.take_prepared_controller(
                snapshot.controller, generation=snapshot.generation)
            previous = self.controllers.get(snapshot.controller)
            if prepared is not None:
                self.controllers[snapshot.controller] = prepared
                self.controller_config = dict(snapshot.controller_settings)
                self.state.mark_controller_settings_applied(snapshot.controller, prepared_revision)
            active = self.controllers.get(snapshot.controller)
            if active is not None:
                active_envelope = getattr(active, "envelope", None)
                reusable_baseline = None
                if not feature_changed and active_envelope is not None:
                    target_feature = self._envelope_feature_signature(active)
                    for candidate in (outgoing, previous):
                        candidate_envelope = getattr(candidate, "envelope", None)
                        if (candidate_envelope is not None
                                and self._envelope_feature_signature(candidate) == target_feature
                                and candidate_envelope.baseline is not None):
                            reusable_baseline = tuple(candidate_envelope.baseline)
                            break
                    if reusable_baseline is not None:
                        active_envelope.baseline = reusable_baseline
                keep_calibration = bool(
                    not feature_changed and active_envelope is not None
                    and active_envelope.baseline is not None
                )
                active.reset(keep_calibration=keep_calibration)
                if controller_definition(snapshot.controller).requires_calibration:
                    self.state.update_controller_calibration(
                        snapshot.controller, keep_calibration,
                        generation=snapshot.generation,
                        calibration_epoch=snapshot.calibration_epoch,
                    )
            self._active_controller = snapshot.controller
            self.actuator.disarm()
            self.actuator.cancel_uncommitted()
            self.actuator.reset(preserve_refractory=True)
            self.preview_actuator.disarm()
            self.preview_actuator.reset(preserve_refractory=True)
            self._last_controller_generation = snapshot.generation

        diagnostics: dict[str, Any] = {}
        command = np.zeros((1, self.config.chunk_size), dtype=np.float64)
        controller_preview = np.zeros((1, self.config.chunk_size), dtype=np.float64)
        accounting_command = np.zeros(self.config.chunk_size, dtype=np.float64)
        possible_accounted: list[tuple[str, int, int, dict[str, int | str | None]]] = []
        fault_finalized_accounts: tuple[tuple[str, int, int], ...] = ()
        if (not snapshot.transition_pending and snapshot.acquiring and snapshot.mode == "closed-loop"
                and snapshot.controller != "none" and snapshot.fault is None):
            controller = self.controllers.get(snapshot.controller)
            if controller is None:
                self.state.fault(f"selected controller {snapshot.controller} is unavailable")
                return raw, command, esn_ms, "selected controller unavailable"
            if controller_definition(snapshot.controller).constructor == "esn_bridge":
                desired_config = (snapshot.stim_mode, snapshot.stim_gain, snapshot.pulse_threshold_std,
                                  snapshot.pulse_window_sec, snapshot.pulse_polarity)
                if desired_config != self._last_esn_config:
                    controller.configure(stim_mode=snapshot.stim_mode, stim_gain=snapshot.stim_gain,
                                         pulse_threshold_std=snapshot.pulse_threshold_std,
                                         pulse_window_sec=snapshot.pulse_window_sec,
                                         pulse_polarity=snapshot.pulse_polarity)
                    self._last_esn_config = desired_config
            valid = np.isfinite(electrode_lfp_mv).all(axis=0)
            if self._last_source_end is not None and source_sample_index != self._last_source_end:
                valid[:] = False
                controller.reset(keep_calibration=False)
            inp = ControllerInput(
                samples_mv=electrode_lfp_mv, first_sample_index=source_sample_index,
                sample_rate_hz=self.config.sample_rate,
                analysis_channel_index=snapshot.analysis_channel_index if input_analysis_channel_index is None else input_analysis_channel_index,
                validity_mask=valid, stimulated_mask=stimulated,
                channel_labels=input_labels or snapshot.electrode_labels,
                roles=input_roles or ("input_1", "input_2"),
                latest_sample_index=source_sample_index + self.config.chunk_size - 1,
                region="input", generation=snapshot.generation, feedback=dataclasses.replace(
                    self._feedback, accepted=True, reason="preview", armed=True),
            )
            started = time.perf_counter_ns()
            result = controller.step(inp)
            self.state.update_controller_calibration(
                snapshot.controller, result.diagnostics.calibrated,
                generation=snapshot.generation,
                calibration_epoch=snapshot.calibration_epoch,
            )
            esn_ms = (time.perf_counter_ns() - started) / 1e6
            diagnostics = dataclasses.asdict(result.diagnostics)
            diagnostics["source_sample_index"] = source_sample_index
            diagnostics["latest_sample_index"] = inp.latest_sample_index
            diagnostics["action_kind"] = result.action.kind
            if snapshot.controller != "none":
                diagnostics["pulse_amplitude_V"] = snapshot.stim_gain
            if controller_definition(snapshot.controller).constructor == "esn_bridge":
                model_esn, threshold, peak, fired = self.esn.diagnostics(self.config.chunk_size)
                pulse_threshold.fill(threshold)
                pulse_peak.fill(peak)
                pulse_fired.fill(float(fired))
                diagnostics.update({"threshold_mV": threshold, "peak_mV": peak, "pulse_fired": bool(fired)})
            self.preview_actuator.arm()
            # A zero physical trigger level must not hide the controller's proposed
            # timing.  Until a hardware level is configured, render preview pulses
            # at a normalized 1 V while keeping the real AO command safely at zero.
            preview_amplitude_v = snapshot.stim_gain if snapshot.stim_gain > 0 else 1.0
            preview_result = self.preview_actuator.process(
                result.action, first_sample_index=source_sample_index,
                sample_count=self.config.chunk_size, sample_rate_hz=self.config.sample_rate,
                armed=True, validity_mask=valid, amplitude_v=preview_amplitude_v,
                generation=snapshot.generation, scheduler_lead_samples=0,
                latest_sample_index=source_sample_index + self.config.chunk_size - 1,
                controller_id=snapshot.controller,
            )
            controller_preview = preview_result.waveform_v.reshape(1, -1)
            self.preview_actuator.complete_preview()
            with self._actuator_lock:
                if snapshot.armed:
                    self.actuator.arm()
                else:
                    self.actuator.disarm()
                act = self.actuator.process(
                    result.action, first_sample_index=source_sample_index,
                    sample_count=self.config.chunk_size, sample_rate_hz=self.config.sample_rate,
                    armed=snapshot.armed, validity_mask=valid,
                    amplitude_v=snapshot.stim_gain, generation=snapshot.generation,
                    scheduler_lead_samples=0 if finite_ao else self.config.ao_lead_samples,
                    enforce_sample_interval=not finite_ao,
                    latest_sample_index=source_sample_index + self.config.chunk_size - 1,
                    controller_id=snapshot.controller,
                )
                self._last_pulse_events = act.pulse_events
                actuator_plans = act.pulse_plans
            raw = act.waveform_v.reshape(1, -1)
            command = raw.copy()
            pulse_fired = (raw != 0).astype(np.float64)
            # Finite AO has no scheduled physical onset on the AI clock.
            # Only clocked output can use these indices for an artifact mask.
            for event in (() if finite_ao else act.pulse_events):
                if event.status in {"rendered_for_ao", "committed_tail_rendered"}:
                    start = event.target_onset_sample_index
                    stop = start + round(self.actuator.pulse_duration_ms * self.config.sample_rate / 1000.0)
                    stop += round(self.config.stimulation_recovery_ms * self.config.sample_rate / 1000.0)
                    self._stimulated_intervals.append((start, stop))
                    if source_sample_index <= start < source_sample_index + self.config.chunk_size:
                        pulse_threshold[0, start-source_sample_index] = result.diagnostics.target_z
            diagnostics.update({"requested_rate_hz": act.requested_rate_hz,
                                "rendered_pulse_count": act.rendered_count,
                                "actuator_reason": act.reason,
                                "pulse_events": [dataclasses.asdict(event) for event in act.pulse_events]})
            rejected_events = [event for event in act.pulse_events if event.status.startswith("rejected")]
            if rejected_events or not snapshot.armed:
                self._feedback = ActuatorFeedback(False,
                    rejected_events[0].status if rejected_events else "disarmed",
                    applied_rate_hz=None, armed=snapshot.armed)
        else:
            # Account scheduler-reserved/committed/unknown ranges on the local
            # source timeline without rendering or authorizing any AO output.
            with self._actuator_lock:
                self.actuator.disarm()
                if snapshot.fault is not None:
                    fault_finalized_accounts = self.actuator.limit_accounting_to_committed()
                pieces = self.actuator.account_source_interval(
                    source_sample_index, self.config.chunk_size, possible_only=True)
                for position, waveform, pulse_id in pieces:
                    offset = position - source_sample_index
                    accounting_command[offset:offset + waveform.size] += waveform
                    origin = self.actuator.pulse_origin(pulse_id)
                    if origin is not None:
                        possible_accounted.append((pulse_id, position, position + waveform.size, origin))
                    self._publish_local_account(pulse_id, position + waveform.size)
                canceled_accounts = self.actuator.advance_cancelled_accounting(
                    source_sample_index, self.config.chunk_size)
                for pulse_id, watermark in canceled_accounts:
                    self._publish_local_account(pulse_id, watermark)
            raw = np.zeros((1, self.config.chunk_size), dtype=np.float64)
            command.fill(0.0)
            self._last_pulse_events = ()
            self._feedback = ActuatorFeedback(False, "controller inactive", 0.0, armed=False)
        if safety_reason:
            if self._last_pulse_events:
                self._last_pulse_events = tuple(
                    dataclasses.replace(event, status="rejected_safety", rendered_sample_count=0)
                    if event.status in {"rendered_for_ao", "committed_tail_rendered"} else event
                    for event in self._last_pulse_events
                )
                diagnostics["pulse_events"] = [dataclasses.asdict(event)
                                               for event in self._last_pulse_events]
                diagnostics["rendered_pulse_count"] = 0
            self._last_admitted_pulse_plans = ()
            self.telemetry.trip()
            LOG.error("Stimulation safety trip: %s", safety_reason)
            self.state.fault(f"stimulation safety trip: {safety_reason}")
        output_permitted = (snapshot.mode == "closed-loop" and snapshot.armed
                            and not snapshot.transition_pending and snapshot.fault is None)
        account_tail = any(event.status == "committed_tail_rendered" for event in self._last_pulse_events)
        if output_permitted:
            safe, safety_reason = self.safety.process(command)
        elif possible_accounted:
            # Conservative possible output advances safety history only. It is
            # never returned as a new AO command and remains provenance-tagged.
            _, safety_reason = self.safety.process(accounting_command)
            safe = np.zeros_like(command)
            for pulse_id, source_start, source_end, origin in possible_accounted:
                ao_start = int(origin["target_onset_sample_index"]) + (
                    source_start - int(origin["source_onset_sample_index"]))
                ao_end = ao_start + (source_end - source_start)
                self.recorder.record_action_stage(
                    sample_index=ao_start, generation=int(origin["generation"]),
                    stage="possible_accounted",
                    controller=str(origin["controller_id"] or "unknown"),
                    request_id=pulse_id,
                    source_sample_index=int(origin["source_onset_sample_index"]),
                    latest_sample_index=origin["latest_sample_index"],
                    target_sample_index=int(origin["target_onset_sample_index"]),
                    range_end_sample_index=ao_end,
                    reason=f"source-accounted range [{source_start}, {source_end})",
                )
        elif account_tail and snapshot.fault is None:
            safe, safety_reason = self.safety.process(command)
            if not output_permitted:
                # The actuator's local source-time accounting is useful for
                # safety history, but this disarmed/draining block is not a new
                # AO command. Preserve its origin and AO coordinates in the
                # separate accounting-only audit stage.
                for event in self._last_pulse_events:
                    if event.status != "committed_tail_rendered" or not event.rendered_sample_count:
                        continue
                    origin = self.actuator.pulse_origin(event.pulse_id)
                    if origin is None or event.rendered_source_sample_index is None:
                        continue
                    source_start = int(event.rendered_source_sample_index)
                    source_end = source_start + int(event.rendered_sample_count)
                    ao_start = int(origin["target_onset_sample_index"]) + (
                        source_start - int(origin["source_onset_sample_index"]))
                    self.recorder.record_action_stage(
                        sample_index=ao_start, generation=int(origin["generation"]),
                        stage="possible_accounted",
                        controller=str(origin["controller_id"] or "unknown"),
                        request_id=event.pulse_id,
                        source_sample_index=int(origin["source_onset_sample_index"]),
                        latest_sample_index=origin["latest_sample_index"],
                        target_sample_index=int(origin["target_onset_sample_index"]),
                        range_end_sample_index=ao_start + (source_end - source_start),
                        reason=f"source-accounted range [{source_start}, {source_end})",
                    )
        else:
            safe, safety_reason = self.safety.process(np.zeros_like(command))
        if not output_permitted:
            safe.fill(0.0)
        if not safety_reason:
            with self._actuator_lock:
                account_updates = self.actuator.mark_source_accounted(
                    source_sample_index, self.config.chunk_size,
                    committed_only=snapshot.fault is not None)
            if snapshot.fault is not None:
                accounted_by_id = dict(account_updates)
                for pulse_id, old_watermark, final_end in fault_finalized_accounts:
                    self._publish_local_account(
                        pulse_id, accounted_by_id.get(pulse_id, old_watermark), final_end)
        if output_permitted and not safety_reason and actuator_plans:
            events_by_id = {event.pulse_id: event for event in self._last_pulse_events}
            admitted: list[SafetyAdmittedPulsePlan] = []
            for plan in actuator_plans:
                event = events_by_id.get(plan.pulse_id)
                if event is None or event.rendered_sample_count <= 0:
                    safety_reason = f"pulse plan {plan.pulse_id} lacks a rendered proposal segment"
                    safe.fill(0.0)
                    admitted.clear()
                    break
                rendered = min(event.rendered_sample_count, plan.waveform_v.size)
                safe_tail, plan_reason = self.safety.admit_pulse_tail(plan.waveform_v[rendered:])
                if plan_reason:
                    safety_reason = f"full pulse plan failed safety admission: {plan_reason}"
                    safe.fill(0.0)
                    admitted.clear()
                    break
                safe_waveform = np.asarray(plan.waveform_v, dtype=np.float64).copy()
                offset = plan.source_onset_sample_index - source_sample_index
                safe_end = min(self.config.chunk_size, offset + rendered)
                if offset < 0 or safe_end - offset != rendered:
                    safety_reason = f"pulse plan {plan.pulse_id} segment is outside its source block"
                    safe.fill(0.0)
                    admitted.clear()
                    break
                safe_waveform[:rendered] = safe[0, offset:safe_end]
                safe_waveform[rendered:] = safe_tail.reshape(-1)
                admitted.append(SafetyAdmittedPulsePlan(
                    plan.pulse_id, plan.generation, plan.source_onset_sample_index,
                    plan.target_onset_sample_index, plan.latest_sample_index, safe_waveform,
                ))
                with self._actuator_lock:
                    self.actuator.admit_safe_plan(plan.pulse_id, safe_waveform)
            if not safety_reason:
                self._last_admitted_pulse_plans = tuple(admitted)
        if safety_reason:
            if self._last_pulse_events:
                self._last_pulse_events = tuple(
                    dataclasses.replace(event, status="rejected_safety", rendered_sample_count=0)
                    if event.status in {"rendered_for_ao", "committed_tail_rendered"} else event
                    for event in self._last_pulse_events
                )
                diagnostics["pulse_events"] = [dataclasses.asdict(event)
                                               for event in self._last_pulse_events]
                diagnostics["rendered_pulse_count"] = 0
            self._last_admitted_pulse_plans = ()
            self.telemetry.trip()
            LOG.error("Stimulation safety trip: %s", safety_reason)
            self.state.fault(f"stimulation safety trip: {safety_reason}")
        if safety_reason or not output_permitted:
            self._feedback = ActuatorFeedback(False, safety_reason or "disarmed or draining",
                                              applied_rate_hz=None, armed=False)
        elif not any(event.status.startswith("rejected") for event in self._last_pulse_events):
            self._feedback = ActuatorFeedback(True, "request accepted pending AO scheduling",
                                              applied_rate_hz=None, armed=True)
        if snapshot.acquiring:
            self._last_source_end = source_sample_index + self.config.chunk_size

        if submit_pulse is not None:
            for plan in self._last_admitted_pulse_plans:
                submit_pulse(plan)

        if snapshot.recording and snapshot.acquiring:
            self.recorder.submit(RecordBlock(
                source_sample_index, command_target_index, recording_ai.copy(), raw.copy(), model_esn.copy(),
                pulse_threshold.copy(), pulse_peak.copy(), pulse_fired.copy(), safe.copy(),
                actual_stim.copy() if actual_stim is not None else None,
                snapshot.armed,
                float(snapshot.armed),
                electrode_lfp_mv.copy(), snapshot.controller, snapshot.generation, diagnostics,
                self._recording_settings_json(snapshot),
            ))
        self._last_diagnostics = diagnostics
        if snapshot.acquiring:
            self._feature_signature = feature_signature
            self._source_interpretation_signature = source_interpretation_signature
            self._observed_calibration_epoch = snapshot.calibration_epoch

        # Display-only proposed trigger waveform.
        preview = controller_preview if snapshot.controller != "none" else np.full_like(safe, np.nan)
        threshold_preview = np.full_like(safe, np.nan)
        self._input_source_kind = ("electrode_mV" if input_is_electrode_mV else "ni_ai_raw_V")
        self._ui_input_signature = (
            tuple(snapshot.electrode_labels), int(snapshot.analysis_channel_index), labels, roles,
            int(input_analysis_channel), self._input_source_kind,
        )
        self._publish_ui(electrode_lfp_mv, safe, preview, threshold_preview, snapshot, safety_reason)
        self.sample_index = source_sample_index + self.config.chunk_size
        return raw, safe, esn_ms, safety_reason

    def _recording_settings_json(self, snapshot: StateSnapshot) -> str:
        cached = self._recording_settings_cache
        if cached is not None and cached[0] == snapshot:
            return cached[1]
        armed_settings = {
                "controller": snapshot.controller,
                "analysis_channel": snapshot.analysis_channel_index,
                "analysis_channel_name": snapshot.electrode_labels[snapshot.analysis_channel_index],
                "controller_settings": dict(snapshot.controller_settings),
                "pulse_detection": {
                    "threshold_std": snapshot.pulse_threshold_std,
                    "baseline_window_s": snapshot.pulse_window_sec,
                    "polarity": snapshot.pulse_polarity,
                },
                "trigger": {
                    "level_V": snapshot.stim_gain,
                    "duration_ms": snapshot.trigger_duration_ms,
                    "polarity": snapshot.trigger_polarity,
                    "minimum_interval_s": snapshot.trigger_refractory_s,
                },
        }
        encoded = json.dumps(armed_settings, sort_keys=True, separators=(",", ":"))
        self._recording_settings_cache = (snapshot, encoded)
        return encoded

    def _publish_ui(self, ai: np.ndarray, ao: np.ndarray, preview: np.ndarray, threshold: np.ndarray,
                    snapshot: StateSnapshot,
                    safety_reason: Optional[str]) -> None:
        raise NotImplementedError("Echo Chamber requires the off-thread UI processing core")


@dataclass(frozen=True)
class UiJob:
    """A best-effort display update, independent of real-time acquisition."""

    ai: np.ndarray
    ao: np.ndarray
    preview: np.ndarray
    threshold: np.ndarray
    sample_indices: np.ndarray
    snapshot: StateSnapshot
    safety_reason: Optional[str]
    controller_diagnostics: dict[str, Any]
    input_source_kind: str
    display_sequence: int
    display_overwritten_points: int
    display_jobs_replaced: int
    display_interpretation_generation: int
    display_window_capacity_points: int


class AsyncUiProcessingCore(ProcessingCore):
    """Moves UI downsampling and JSON serialization off the DAQ thread."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._ui_jobs: queue.Queue[Optional[UiJob]] = queue.Queue(maxsize=self.config.ui_queue_packets)
        self._ui_stopping = threading.Event()
        self._display_step = max(1, int(self.config.visual_downsample))
        self._display_capacity_points = max(1, int(math.ceil(
            self.config.sample_rate * max(1.0, self.config.ui_interval_s * 4) / self._display_step
        )))
        self._display_ring = UiDisplayRing(self._display_capacity_points)
        self._display_sequence = 0
        self._display_overwritten_points = 0
        self._display_jobs_replaced = 0
        self._display_interpretation_generation = 0
        self._display_interpretation_signature: Optional[tuple[Any, ...]] = None
        self._ui_thread = threading.Thread(target=self._ui_worker, name="ui-serializer", daemon=True)
        self._ui_thread.start()

    def close_ui(self) -> None:
        self._ui_stopping.set()
        with contextlib.suppress(queue.Empty):
            if self._ui_jobs.full():
                self._ui_jobs.get_nowait()
        with contextlib.suppress(queue.Full):
            self._ui_jobs.put_nowait(None)
        self._ui_thread.join(timeout=3.0)

    def _publish_ui(self, ai: np.ndarray, ao: np.ndarray, preview: np.ndarray, threshold: np.ndarray,
                    snapshot: StateSnapshot,
                    safety_reason: Optional[str]) -> None:
        # Keep only a fixed 100 ms source window of already-decimated display
        # data. These arrays are display-only; recording and controller input
        # retain every acquired sample.
        signature = self._ui_input_signature
        if self._display_interpretation_signature is None:
            self._display_interpretation_signature = signature
        elif signature != self._display_interpretation_signature:
            self._display_overwritten_points += self._display_ring.clear()
            with contextlib.suppress(queue.Empty):
                pending = self._ui_jobs.get_nowait()
                if pending is not None:
                    self._display_jobs_replaced += 1
            self._display_interpretation_generation += 1
            self._display_interpretation_signature = signature
        self._display_overwritten_points += self._display_ring.append(
            self.sample_index, ai, ao, preview, threshold, self._display_step
        )
        now = time.perf_counter_ns()
        if (now - self.last_ui_ns) / 1e9 < self.config.ui_interval_s:
            return
        sample_indices, display_ai, display_ao, display_preview, display_threshold = (
            self._display_ring.take_new_points()
        )
        replaced = False
        if self._ui_jobs.full():
            with contextlib.suppress(queue.Empty):
                pending = self._ui_jobs.get_nowait()
                if pending is not None:
                    replaced = True
        if replaced:
            self._display_jobs_replaced += 1
        self._display_sequence += 1
        job = UiJob(
            display_ai, display_ao, display_preview, display_threshold, sample_indices,
            snapshot, safety_reason, dict(self._last_diagnostics), self._input_source_kind,
            self._display_sequence, self._display_overwritten_points, self._display_jobs_replaced,
            self._display_interpretation_generation, self._display_capacity_points,
        )
        self._display_ring.mark_emitted(sample_indices)
        self.last_ui_ns = now
        with contextlib.suppress(queue.Full):
            self._ui_jobs.put_nowait(job)

    def _ui_worker(self) -> None:
        while not self._ui_stopping.is_set():
            try:
                job = self._ui_jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if job is None:
                return
            try:
                snapshot = job.snapshot
                telemetry = self.telemetry.snapshot()
                telemetry["recorder_submit_wait"] = self.recorder.submit_wait_snapshot()
                packet = json.dumps(json_safe({
                    "ai": job.ai,
                    "ao": job.ao,
                    "trigger_preview": job.preview,
                    "pulse_threshold_preview": job.threshold,
                    "sample_indices": job.sample_indices,
                    "visual_sample_step": self._display_step,
                    "display_sequence": job.display_sequence,
                    "display_overwritten_points": job.display_overwritten_points,
                    "display_jobs_replaced": job.display_jobs_replaced,
                    "display_interpretation_generation": job.display_interpretation_generation,
                    "display_window_capacity_points": job.display_window_capacity_points,
                    "mode": snapshot.mode,
                    "is_recording": snapshot.recording,
                    "is_acquiring": snapshot.acquiring,
                    "stim_mode": snapshot.stim_mode,
                    "stim_gain": snapshot.stim_gain,
                    "pulse_amplitude_V": (snapshot.stim_gain if snapshot.controller != "none" else None),
                    "max_pulse_amplitude_V": self.config.safety.max_command_v,
                    "pulse_threshold_std": snapshot.pulse_threshold_std,
                    "pulse_window_sec": snapshot.pulse_window_sec,
                    "pulse_polarity": snapshot.pulse_polarity,
                    "trigger_duration_ms": snapshot.trigger_duration_ms,
                    "trigger_polarity": snapshot.trigger_polarity,
                    "trigger_refractory_s": snapshot.trigger_refractory_s,
                    "output_ready": snapshot.output_ready,
                    "armed": snapshot.armed,
                    "fs": self.config.sample_rate / self.config.visual_downsample,
                    "sample_rate_hz": self.config.sample_rate,
                    "fault": snapshot.fault,
                    "esn_ready": snapshot.esn_ready,
                    "controller": snapshot.controller,
                    "controller_ready": snapshot.controller_ready,
                    "controller_calibrated": snapshot.controller_calibrated,
                    "transition_pending": snapshot.transition_pending,
                    "controller_settings": dict(snapshot.controller_settings),
                    "config_generation": snapshot.generation,
                    "input_mapping_locked": snapshot.input_mapping_locked,
                    "controller_diagnostics": job.controller_diagnostics,
                    "safety_trip": job.safety_reason,
                    "telemetry": telemetry,
                    "channels": list(snapshot.electrode_labels),
                    "ao_is_command": True,
                    "ai_unit": "mV",
                    "ao_unit": "V",
                    "amplifier_gain": list(self.config.amplifier_gain),
                    "ao_command_gain_v_per_esn_unit": self.config.ao_command_gain_v_per_esn_unit,
                    "input_source_kind": job.input_source_kind,
                }), allow_nan=False)
                self.event_loop.call_soon_threadsafe(self.hub.publish, packet)
            except Exception:
                LOG.exception("UI serialization failed")


class BaseDaq:
    def __init__(self, config: AppConfig, state: RuntimeState, core: ProcessingCore, telemetry: Telemetry) -> None:
        self.config = config
        self.state = state
        self.core = core
        self.telemetry = telemetry
        self.last_command = np.zeros((1, config.chunk_size), dtype=np.float64)

    def run(self) -> None:
        raise NotImplementedError

    def request_safe_zero(self) -> None:
        self.last_command.fill(0.0)


@dataclass
class AoScheduleStats:
    submitted_blocks: int = 0
    zero_substitutions: int = 0
    late_commands: int = 0
    active_demand_misses: int = 0
    pulse_tail_misses: int = 0
    pulse_committed_samples: int = 0
    fault_rejections: int = 0
    cancelled_blocks: int = 0
    reconciled_blocks: int = 0
    min_queued_samples: Optional[int] = None
    max_write_ms: float = 0.0
    max_loop_pause_ms: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def submitted(self, late: bool) -> None:
        with self.lock:
            self.submitted_blocks += 1
            self.late_commands += int(late)

    def fault_rejected(self) -> None:
        with self.lock:
            self.fault_rejections += 1

    def cancelled(self) -> None:
        with self.lock:
            self.cancelled_blocks += 1

    def refill(self, queued: int, zeros: int, write_ms: float, pause_ms: float) -> None:
        with self.lock:
            self.zero_substitutions += zeros
            self.min_queued_samples = queued if self.min_queued_samples is None else min(self.min_queued_samples, queued)
            self.max_write_ms = max(self.max_write_ms, write_ms)
            self.max_loop_pause_ms = max(self.max_loop_pause_ms, pause_ms)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "submitted_blocks": self.submitted_blocks,
                "zero_substitutions": self.zero_substitutions,
                "late_commands": self.late_commands,
                "active_demand_misses": self.active_demand_misses,
                "pulse_tail_misses": self.pulse_tail_misses,
                "pulse_committed_samples": self.pulse_committed_samples,
                "fault_rejections": self.fault_rejections,
                "cancelled_blocks": self.cancelled_blocks,
                "reconciled_blocks": self.reconciled_blocks,
                "min_queued_samples": self.min_queued_samples,
                "max_write_ms": self.max_write_ms,
                "max_loop_pause_ms": self.max_loop_pause_ms,
            }


class AoDrainBarrier:
    """Tracks successfully written command samples and counter-based drain completion."""

    def __init__(self) -> None:
        self.last_nonzero_end = 0
        self.last_zero_commit_end = 0
        self.pending_generation: Optional[int] = None
        self.end_sample = 0

    def committed(self, first_sample: int, blocks: list[np.ndarray], chunk_size: int) -> None:
        end = first_sample + len(blocks) * chunk_size
        all_zero = True
        for offset, block in enumerate(blocks):
            nonzero = np.flatnonzero(np.asarray(block) != 0.0)
            if nonzero.size:
                all_zero = False
                self.last_nonzero_end = max(self.last_nonzero_end,
                                            first_sample + offset * chunk_size + int(nonzero[-1]) + 1)
        if all_zero:
            self.last_zero_commit_end = end

    def committed_samples(self, first_sample: int, samples: np.ndarray) -> None:
        values = np.asarray(samples, dtype=np.float64).reshape(-1)
        if values.size == 0:
            return
        nonzero = np.flatnonzero(values != 0.0)
        if nonzero.size:
            self.last_nonzero_end = max(self.last_nonzero_end,
                                        int(first_sample) + int(nonzero[-1]) + 1)
        else:
            self.last_zero_commit_end = max(self.last_zero_commit_end,
                                            int(first_sample) + values.size)

    def begin(self, generation: int, generated_sample_count: int) -> None:
        self.pending_generation = generation
        self.end_sample = max(generated_sample_count, self.last_nonzero_end)

    def preserve_until(self, exclusive_end: int) -> None:
        self.end_sample = max(self.end_sample, int(exclusive_end))

    def drained(self, generation: int, generated_sample_count: int) -> bool:
        # ``generated_sample_count`` is the next sample index to be generated.
        # Reaching exclusive_end means only samples through exclusive_end - 1
        # have left the device buffer; one additional generated sample proves
        # the first post-output sample (zero) has actually advanced.
        barrier_end = self.end_sample + 1
        return (self.pending_generation == generation
                and generated_sample_count >= barrier_end
                and self.last_zero_commit_end >= barrier_end)

    def acknowledge(self) -> None:
        self.pending_generation = None


class AoCommandLifecycle:
    """Shared reservation, generation cancellation and pulse-tail policy for NI and mock AO."""

    def __init__(self) -> None:
        self.commands: dict[int, tuple[np.ndarray, int, tuple[Any, ...]]] = {}
        self.committed_pulse_samples: dict[str, int] = {}
        self.pulse_exclusive_ends: dict[str, int] = {}
        # Successfully written AO blocks remain recognizable until the sample
        # clock consumes them. This bounded ledger makes a later source-timeline
        # tail submission idempotent without writing or acknowledging it twice.
        self.owned_blocks: dict[int, tuple[np.ndarray, int, tuple[Any, ...]]] = {}
        self.max_owned_blocks = 512
        self.pulse_local_required_end: dict[str, int] = {}
        self.pulse_plan_end: dict[str, int] = {}
        self.pulse_local_accounted_until: dict[str, int] = {}
        self.pulse_source_onset: dict[str, int] = {}
        self.pulse_target_onset: dict[str, int] = {}
        self.pulse_waveform_size: dict[str, int] = {}
        self.pulse_ao_status: dict[str, np.ndarray] = {}
        self.pulse_local_finalized: set[str] = set()
        self.reserved_blocks: dict[int, tuple[np.ndarray, int, tuple[Any, ...]]] = {}

    @staticmethod
    def _ownership_signature(events: tuple[Any, ...]) -> tuple[tuple[Any, ...], ...]:
        return tuple(sorted((
            event.pulse_id, int(event.generation), int(event.source_onset_sample_index),
            int(event.target_onset_sample_index), int(event.rendered_sample_count),
        ) for event in events if getattr(event, "pulse_id", None)))

    def reconcile_owned(self, target: int, waveform: np.ndarray,
                        events: tuple[Any, ...]) -> bool | None:
        """Return True for an exact idempotent resend, False for conflict, else None."""
        owned = self.owned_blocks.get(int(target))
        if owned is None:
            return None
        incoming = np.asarray(waveform, dtype=np.float64).reshape(-1)
        same_waveform = incoming.shape == owned[0].shape and np.array_equal(incoming, owned[0])
        incoming_owner = self._ownership_signature(tuple(events))
        owned_owner = self._ownership_signature(owned[2])
        if same_waveform and incoming_owner and incoming_owner == owned_owner:
            return True
        return False

    def record_owned(self, target: int, waveform: np.ndarray, generation: int,
                     events: tuple[Any, ...]) -> None:
        if len(self.owned_blocks) >= self.max_owned_blocks and target not in self.owned_blocks:
            raise RuntimeError("AO ownership ledger reached its bounded capacity")
        self.owned_blocks[int(target)] = (
            np.asarray(waveform, dtype=np.float64).reshape(-1).copy(), int(generation), tuple(events))

    def pulse_outcomes(self, target: int, entry: tuple[np.ndarray, int, tuple[Any, ...]],
                       chunk_size: int, status: str, reason: str = "", *,
                       sample_start: int | None = None,
                       sample_end: int | None = None) -> tuple[PulseAoOutcome, ...]:
        block_start = int(target) * int(chunk_size)
        block_end = block_start + int(chunk_size)
        if sample_start is not None:
            block_start = max(block_start, int(sample_start))
        if sample_end is not None:
            block_end = min(block_end, int(sample_end))
        outcomes: list[PulseAoOutcome] = []
        seen: set[str] = set()
        for event in entry[2]:
            pulse_id = getattr(event, "pulse_id", None)
            if not pulse_id or pulse_id in seen:
                continue
            seen.add(pulse_id)
            start = self.pulse_target_onset.get(pulse_id, int(event.target_onset_sample_index))
            end = start + self.pulse_waveform_size.get(pulse_id, int(event.rendered_sample_count))
            lo, hi = max(start, block_start), min(end, block_end)
            if lo < hi:
                status_code = {"reserved": 1, "committed": 2,
                               "cancelled": 3, "write_unknown": 4}[status]
                ao_status = self.pulse_ao_status.get(pulse_id)
                if ao_status is not None:
                    rel_lo, rel_hi = lo - start, hi - start
                    target_status = ao_status[rel_lo:rel_hi]
                    if status_code == 1:
                        target_status[target_status == 0] = 1
                    elif status_code == 2:
                        target_status[:] = 2
                    elif status_code == 3:
                        target_status[(target_status != 2) & (target_status != 4)] = 3
                    else:
                        target_status[(target_status != 2) & (target_status != 3)] = 4
                    if np.all((ao_status == 2) | (ao_status == 3)):
                        resolved_prefix = int(np.flatnonzero(ao_status == 3)[0]) \
                            if np.any(ao_status == 3) else ao_status.size
                        source_onset = self.pulse_source_onset[pulse_id]
                        self.pulse_local_required_end[pulse_id] = min(
                            self.pulse_plan_end[pulse_id], source_onset + resolved_prefix)
                outcomes.append(PulseAoOutcome(
                    pulse_id, int(entry[1]), lo, hi, status, reason,
                    int(event.source_onset_sample_index), int(start),
                    event.latest_sample_index, getattr(event, "controller_id", None)))
        return tuple(outcomes)

    def plan_outcomes(self, plans: tuple[SafetyAdmittedPulsePlan, ...],
                      events: tuple[Any, ...], status: str, reason: str) -> tuple[PulseAoOutcome, ...]:
        event_by_id = {getattr(event, "pulse_id", None): event for event in events}
        outcomes: list[PulseAoOutcome] = []
        for plan in plans:
            event = event_by_id.get(plan.pulse_id)
            size = int(plan.waveform_v.size)
            if plan.pulse_id not in self.pulse_ao_status:
                if len(self.pulse_ao_status) >= self.max_owned_blocks:
                    raise RuntimeError("AO pulse outcome ledger reached its bounded capacity")
                self.pulse_source_onset[plan.pulse_id] = int(plan.source_onset_sample_index)
                self.pulse_target_onset[plan.pulse_id] = int(plan.target_onset_sample_index)
                self.pulse_waveform_size[plan.pulse_id] = size
                self.pulse_plan_end[plan.pulse_id] = int(plan.source_onset_sample_index) + size
                self.pulse_local_required_end[plan.pulse_id] = int(plan.source_onset_sample_index) + size
                self.pulse_local_accounted_until[plan.pulse_id] = int(plan.source_onset_sample_index)
                self.pulse_ao_status[plan.pulse_id] = np.zeros(size, dtype=np.uint8)
            if status == "cancelled":
                self.pulse_ao_status[plan.pulse_id][:] = 3
                self.pulse_local_required_end[plan.pulse_id] = int(plan.source_onset_sample_index)
            outcomes.append(PulseAoOutcome(
                plan.pulse_id, int(plan.generation), int(plan.target_onset_sample_index),
                int(plan.target_onset_sample_index + size), status, reason,
                int(plan.source_onset_sample_index), int(plan.target_onset_sample_index),
                getattr(event, "latest_sample_index", plan.latest_sample_index),
                getattr(event, "controller_id", None),
            ))
        return tuple(outcomes)

    def mark_reserved(self, target: int, entry: tuple[np.ndarray, int, tuple[Any, ...]],
                      chunk_size: int) -> tuple[PulseAoOutcome, ...]:
        self.reserved_blocks[int(target)] = entry
        return self.pulse_outcomes(target, entry, chunk_size, "reserved", "NI write reserved before I/O")

    def mark_terminal(self, target: int, entry: tuple[np.ndarray, int, tuple[Any, ...]],
                      chunk_size: int, status: str, reason: str = "") -> tuple[PulseAoOutcome, ...]:
        if status != "committed":
            self.reserved_blocks.pop(int(target), None)
        return self.pulse_outcomes(target, entry, chunk_size, status, reason)

    def release_reservation(self, target: int) -> None:
        self.reserved_blocks.pop(int(target), None)

    def acknowledge_local(self, pulse_id: str, accounted_until: int,
                          finalized_end: int | None = None) -> None:
        """Merge an idempotent cumulative source-accounting watermark."""
        pulse_id = str(pulse_id)
        if (pulse_id not in self.pulse_local_required_end
                and len(self.pulse_local_required_end) >= self.max_owned_blocks):
            raise RuntimeError("AO local-accounting ledger reached its bounded capacity")
        if finalized_end is not None:
            end = int(finalized_end)
            self.pulse_local_finalized.add(pulse_id)
            full_end = self.pulse_plan_end.get(
                pulse_id, self.pulse_local_required_end.get(pulse_id, end))
            self.pulse_local_required_end[pulse_id] = min(full_end, end)
        acknowledged = max(self.pulse_local_accounted_until.get(pulse_id, -1), int(accounted_until))
        required = self.pulse_local_required_end.get(pulse_id)
        if required is not None:
            acknowledged = min(acknowledged, required)
        self.pulse_local_accounted_until[pulse_id] = acknowledged

    def acknowledge_events(self, events: tuple[Any, ...]) -> None:
        """Acknowledge source slices represented by an already-safety-processed submit."""
        for event in events:
            if not getattr(event, "pulse_id", None) or not event.rendered_sample_count:
                continue
            # ProcessingCore supplies the block's latest used index. This is a
            # cumulative watermark; the admitted plan end caps it exactly.
            through = (int(event.latest_sample_index) + 1 if event.latest_sample_index is not None
                      else int(event.source_onset_sample_index) + int(event.rendered_sample_count))
            required = self.pulse_local_required_end.get(event.pulse_id)
            if required is not None:
                through = min(through, required)
            self.acknowledge_local(event.pulse_id, through)

    def cancel_uncommitted_events(self, events: tuple[Any, ...]) -> None:
        for event in events:
            pulse_id = getattr(event, "pulse_id", None)
            if not pulse_id or self.committed_pulse_samples.get(pulse_id, 0) > 0:
                continue
            if any(any(owned.pulse_id == pulse_id for owned in entry[2])
                   for entry in self.reserved_blocks.values()):
                continue
            if any(any(owned.pulse_id == pulse_id for owned in entry[2])
                   for entry in self.owned_blocks.values()):
                continue
            # Keep plan coordinates until generated output and source-local
            # accounting both retire the pulse; cancellation alone is not a
            # lifetime boundary for a multi-block admitted plan.

    def retire_generated(self, generated_sample_count: int, chunk_size: int) -> None:
        consumed_before = int(generated_sample_count) // int(chunk_size)
        for target in tuple(self.owned_blocks):
            owned_events = self.owned_blocks[target][2]
            locally_complete = all(
                event.pulse_id in self.pulse_local_required_end
                and self.pulse_local_accounted_until.get(event.pulse_id, -1)
                >= self.pulse_local_required_end[event.pulse_id]
                for event in owned_events if getattr(event, "pulse_id", None)
            )
            if target < consumed_before and locally_complete:
                self.owned_blocks.pop(target, None)
        active_ids = {event.pulse_id for _, _, events in self.owned_blocks.values()
                      for event in events if getattr(event, "pulse_id", None)}
        active_ids.update(event.pulse_id for _, _, events in self.commands.values()
                          for event in events if getattr(event, "pulse_id", None))
        active_ids.update(event.pulse_id for _, _, events in self.reserved_blocks.values()
                          for event in events if getattr(event, "pulse_id", None))
        active_ids.update(pulse_id for pulse_id, required in self.pulse_local_required_end.items()
                          if self.pulse_local_accounted_until.get(pulse_id, -1) < required)
        active_ids.update(
            pulse_id for pulse_id, status in self.pulse_ao_status.items()
            if np.any((status == 0) | (status == 1) | (status == 4))
        )
        for pulse_id in tuple(self.pulse_local_required_end):
            if pulse_id not in active_ids:
                self.pulse_local_required_end.pop(pulse_id, None)
                self.pulse_plan_end.pop(pulse_id, None)
                self.pulse_local_accounted_until.pop(pulse_id, None)
                self.pulse_source_onset.pop(pulse_id, None)
                self.pulse_target_onset.pop(pulse_id, None)
                self.pulse_waveform_size.pop(pulse_id, None)
                self.pulse_ao_status.pop(pulse_id, None)
                self.pulse_local_finalized.discard(pulse_id)

    def submit(self, target: int, waveform: np.ndarray, generation: int,
               events: tuple[Any, ...] = (), *, chunk_size: int | None = None,
               pulse_plans: tuple[SafetyAdmittedPulsePlan, ...] = ()) -> None:
        value = np.asarray(waveform, dtype=np.float64).copy()
        events = tuple(event for event in events
                       if event.status in {"rendered_for_ao", "committed_tail_rendered"}
                       and event.rendered_sample_count > 0)
        origin_event_by_id = {event.pulse_id: event for event in events}
        existing = self.commands.get(target)
        if existing is not None and existing[1] != generation and (
                target in self.reserved_blocks or any(
                    self.committed_pulse_samples.get(event.pulse_id, 0) > 0 for event in existing[2])):
            # Never replace a staged old-generation tail after its pulse has
            # started. Its complete safe plan owns these original AO samples.
            return
        self.commands[target] = (value, generation, tuple(events))
        if pulse_plans and (chunk_size is None or chunk_size <= 0):
            raise ValueError("chunk_size is required to stage complete pulse plans")
        for plan in pulse_plans:
            if (plan.pulse_id not in self.pulse_local_required_end
                    and len(self.pulse_local_required_end) >= self.max_owned_blocks):
                raise RuntimeError("AO local-accounting ledger reached its bounded capacity")
            self.pulse_local_required_end[plan.pulse_id] = (
                int(plan.source_onset_sample_index) + int(plan.waveform_v.size))
            self.pulse_plan_end[plan.pulse_id] = self.pulse_local_required_end[plan.pulse_id]
            self.pulse_source_onset[plan.pulse_id] = int(plan.source_onset_sample_index)
            self.pulse_target_onset[plan.pulse_id] = int(plan.target_onset_sample_index)
            self.pulse_waveform_size[plan.pulse_id] = int(plan.waveform_v.size)
            if plan.pulse_id not in self.pulse_ao_status:
                self.pulse_ao_status[plan.pulse_id] = np.zeros(plan.waveform_v.size, dtype=np.uint8)
            cursor = 0
            while cursor < plan.waveform_v.size:
                absolute = plan.target_onset_sample_index + cursor
                block, offset = divmod(absolute, int(chunk_size))
                count_samples = min(int(chunk_size) - offset, plan.waveform_v.size - cursor)
                old = self.commands.get(block)
                if old is not None and old[1] != plan.generation and any(
                        self.committed_pulse_samples.get(event.pulse_id, 0) > 0 for event in old[2]):
                    cursor += count_samples
                    continue
                if old is None or old[1] != plan.generation:
                    block_value = np.zeros(int(chunk_size), dtype=np.float64)
                    block_events: tuple[Any, ...] = ()
                else:
                    block_value = old[0].copy()
                    block_events = old[2]
                block_value[offset:offset + count_samples] = plan.waveform_v[cursor:cursor + count_samples]
                block_events = tuple(event for event in block_events if event.pulse_id != plan.pulse_id)
                block_events += (PulseEvent(
                    plan.pulse_id, plan.source_onset_sample_index,
                    plan.source_onset_sample_index, plan.target_onset_sample_index,
                    "rendered_for_ao", plan.generation, count_samples, plan.latest_sample_index,
                    getattr(origin_event_by_id.get(plan.pulse_id), "controller_id", None),
                ),)
                self.commands[block] = (block_value, plan.generation, block_events)
                cursor += count_samples

    def switch(self, old_generation: int) -> tuple[list[tuple[int, tuple[np.ndarray, int, tuple[Any, ...]]]],
                                                   list[tuple[int, tuple[np.ndarray, int, tuple[Any, ...]]]]]:
        """Keep tails for pulses with AO committed samples at their original target indices."""
        cancelled = []
        preserved = []
        for target, entry in tuple(self.commands.items()):
            if entry[1] > old_generation:
                continue
            waveform, generation, events = entry
            if target in self.reserved_blocks:
                preserved.append((target, entry))
                continue
            keep_events = tuple(event for event in events
                                if self.committed_pulse_samples.get(event.pulse_id, 0) > 0)
            if keep_events:
                self.commands[target] = (waveform, generation, keep_events)
                preserved.append((target, self.commands[target]))
            else:
                self.commands.pop(target, None)
                cancelled.append((target, entry))
        return cancelled, preserved

    def eligible(self, entry: tuple[np.ndarray, int, tuple[Any, ...]], generation: int,
                 transition_pending: bool) -> bool:
        if entry[1] == generation:
            return True
        return bool(transition_pending and entry[2] and all(
            self.committed_pulse_samples.get(event.pulse_id, 0) > 0 for event in entry[2]
        ))

    def has_committed_pulse(self, events: tuple[Any, ...]) -> bool:
        return any(self.committed_pulse_samples.get(event.pulse_id, 0) > 0 for event in events)

    @staticmethod
    def missing_refill_is_urgent(first_target: int, available_blocks: int,
                                 generated_samples: int, chunk_size: int,
                                 deadline_samples: int) -> bool:
        """Whether the first unavailable target would cross the safe queue deadline.

        A block's input is available only after its last sample has arrived and
        processing has submitted its AO command. Do not write an irreversible
        zero for a farther-future block just because the scheduler refills a
        batch at the half-lead watermark.
        """
        queued_after_available = ((first_target + available_blocks) * chunk_size
                                  - generated_samples)
        return queued_after_available <= deadline_samples

    def committed(self, events: tuple[Any, ...], sample_rate: int, *,
                  target_block: int | None = None, chunk_size: int | None = None,
                  committed_samples: int | None = None) -> None:
        for event in events:
            if event.rendered_sample_count:
                count_samples = int(event.rendered_sample_count)
                if target_block is not None and chunk_size is not None and committed_samples is not None:
                    block_start = int(target_block) * int(chunk_size)
                    block_end = block_start + min(int(chunk_size), max(0, int(committed_samples)))
                    pulse_start = self.pulse_target_onset.get(
                        event.pulse_id, int(event.target_onset_sample_index))
                    pulse_end = pulse_start + self.pulse_waveform_size.get(
                        event.pulse_id, count_samples)
                    count_samples = max(0, min(block_end, pulse_end)
                                        - max(block_start, pulse_start))
                if count_samples <= 0:
                    continue
                self.pulse_source_onset.setdefault(
                    event.pulse_id, int(event.source_onset_sample_index))
                self.committed_pulse_samples[event.pulse_id] = (
                    self.committed_pulse_samples.get(event.pulse_id, 0) + count_samples)
                self.pulse_exclusive_ends[event.pulse_id] = (
                    max(self.pulse_exclusive_ends.get(event.pulse_id, 0),
                        event.target_onset_sample_index + self.pulse_waveform_size.get(
                            event.pulse_id, round(5.0 * sample_rate / 1000.0))))
                if event.pulse_id in self.pulse_local_finalized:
                    onset = self.pulse_source_onset[event.pulse_id]
                    full_end = self.pulse_plan_end.get(
                        event.pulse_id, self.pulse_local_required_end.get(event.pulse_id, onset))
                    committed_end = onset + self.committed_pulse_samples[event.pulse_id]
                    self.pulse_local_required_end[event.pulse_id] = min(full_end, committed_end)


@dataclass(frozen=True)
class GeneratedAoBlock:
    sample_index: int
    waveform_v: np.ndarray
    generation: int
    stage: str


class SimulatedAoScheduler:
    """Deterministic AO clock and generation barrier shared by mock replay and benchmarks."""

    def __init__(self, config: AppConfig, state: RuntimeState,
                 recorder: Optional[H5Recorder] = None, commit_event: Any = None,
                 ao_outcome: Any = None, pulse_outcome: Any = None) -> None:
        self.config, self.state, self.recorder, self.commit_event = config, state, recorder, commit_event
        self.ao_outcome = ao_outcome
        self.pulse_outcome = pulse_outcome
        self.lifecycle = AoCommandLifecycle()
        self.commands = self.lifecycle.commands
        self.lock = threading.RLock()
        self._local_account_queue: queue.Queue[tuple[str, int, int | None]] = queue.Queue(maxsize=512)
        self.generated_sample_count = 0
        self._elapsed_samples = 0.0
        self._next_write_block = config.ao_lead_chunks
        self._committed_output: dict[int, tuple[np.ndarray, int, tuple[Any, ...], str]] = {}
        self._generation = state.snapshot().generation
        self.drain_barrier = AoDrainBarrier()
        self.drain_barrier.last_zero_commit_end = config.ao_lead_samples
        self._committed_pulse_samples = self.lifecycle.committed_pulse_samples
        self._pulse_exclusive_ends = self.lifecycle.pulse_exclusive_ends
        self.stats = {"submitted_blocks": 0, "committed_blocks": 0, "zero_substitutions": 0,
                      "late_commands": 0, "rejected_stale": 0, "cancelled_blocks": 0,
                      "rejected_fault": 0,
                      "active_demand_misses": 0,
                      "pulse_tail_misses": 0,
                      "max_queue_depth": 0, "pulse_requests": 0, "pulse_committed_samples": 0,
                      "reconciled_blocks": 0}

    def submit(self, target_block: int, command: np.ndarray, generation: Optional[int] = None,
               pulse_events: tuple[Any, ...] = (),
               pulse_plans: tuple[SafetyAdmittedPulsePlan, ...] = ()) -> bool:
        value = np.asarray(command, dtype=np.float64).reshape(-1)
        if value.size != self.config.chunk_size:
            raise ValueError(f"AO command has {value.size} samples; expected {self.config.chunk_size}")
        current = self.state.snapshot()
        generation = current.generation if generation is None else int(generation)
        with self.lock:
            self.stats["submitted_blocks"] += 1
            self._drain_local_accounts_locked()
            reserved_entry = self.lifecycle.reserved_blocks.get(int(target_block))
            if reserved_entry is not None:
                # A block reserved before NI I/O is immutable until its write
                # resolves. A newer zero is acknowledged without replacing it.
                if not np.any(value):
                    return bool(generation != reserved_entry[1] or not current.armed
                                or current.transition_pending or current.fault is not None)
                return bool(np.array_equal(value, reserved_entry[0])
                            and int(generation) == reserved_entry[1])
            if not np.any(value) and int(target_block) in self.lifecycle.owned_blocks:
                # A source-thread zero cannot rewrite an already committed
                # pulse block; acknowledge it as a non-authorizing no-op.
                owned_generation = self.lifecycle.owned_blocks[int(target_block)][1]
                if (generation != owned_generation or not current.armed
                        or current.transition_pending or current.fault is not None):
                    return True
            reconciled = self.lifecycle.reconcile_owned(target_block, value, pulse_events)
            if reconciled is True:
                self.stats["reconciled_blocks"] += 1
                self.lifecycle.acknowledge_events(pulse_events)
                self.lifecycle.retire_generated(self.generated_sample_count, self.config.chunk_size)
                return True
            if reconciled is False:
                self.stats["late_commands"] += int(target_block < self._next_write_block)
                return False
            if current.fault is not None:
                self.stats["rejected_fault"] += 1
                self._cancel_submission(target_block, value, generation, pulse_events,
                                        "fault rejected before AO reservation", pulse_plans)
                record_sparse_ao_outcome(self.recorder, sample_index=target_block * self.config.chunk_size,
                    generation=generation, stage="rejected", controller=current.controller,
                    waveform=value, events=pulse_events, reason="latched fault rejected AO command")
                if self.ao_outcome is not None:
                    self.ao_outcome(generation, False, "latched fault rejected AO command")
                return False
            if generation != current.generation:
                self.stats["rejected_stale"] += 1
                self._cancel_submission(target_block, value, generation, pulse_events,
                                        "stale generation rejected before AO reservation", pulse_plans)
                record_sparse_ao_outcome(self.recorder, sample_index=target_block * self.config.chunk_size,
                    generation=generation, stage="rejected", controller=current.controller,
                    waveform=value, events=pulse_events, reason="stale generation rejected AO command")
                return False
            if target_block < self._next_write_block:
                if (not np.any(value) and (not current.armed or current.transition_pending
                                          or current.fault is not None)):
                    return True
                self.stats["late_commands"] += 1
                self._cancel_submission(target_block, value, generation, pulse_events,
                                        "target elapsed before AO reservation", pulse_plans)
                record_sparse_ao_outcome(self.recorder, sample_index=target_block * self.config.chunk_size,
                    generation=generation, stage="late", controller=current.controller,
                    waveform=value, events=pulse_events, reason="target block already passed")
                return False
            self.lifecycle.submit(target_block, value, generation, pulse_events,
                                  chunk_size=self.config.chunk_size, pulse_plans=pulse_plans)
            self.lifecycle.acknowledge_events(pulse_events)
            self.stats["pulse_requests"] += sum(event.status == "rendered_for_ao" for event in pulse_events)
            self.stats["max_queue_depth"] = max(self.stats["max_queue_depth"], len(self.commands))
            return True

    def advance(self, *, service_refill: bool = True) -> GeneratedAoBlock:
        """Commit and generate exactly one AO block, returning hardware-indexed output."""
        with self.lock:
            self._drain_local_accounts_locked()
            chunk = self.config.chunk_size
            sample = self.generated_sample_count
            target = sample // chunk
            snapshot = self.state.snapshot()
            committed = self._committed_output.pop(target, None)
            if committed is None:
                output = np.zeros(chunk, dtype=np.float64)
                stage = "initial_zero" if sample < self.config.ao_lead_samples else "zero_substituted"
                generated_generation, events = snapshot.generation, ()
                if stage == "zero_substituted":
                    self.stats["zero_substitutions"] += 1
                    if self.stats["active_demand_misses"] == 0:
                        self.stats["active_demand_misses"] += 1
                        self.state.fault("simulated AO host refill stalled past committed output")
            else:
                output, generation, events, stage = committed
                generated_generation = generation
            self.generated_sample_count += chunk
            self.lifecycle.retire_generated(self.generated_sample_count, chunk)
            if service_refill:
                self._service_refill_locked()
            if service_refill and self.drain_barrier.drained(snapshot.generation, self.generated_sample_count):
                record_drain_ack(self.recorder, sample_index=self.generated_sample_count,
                    generation=snapshot.generation, controller=snapshot.controller,
                    end_sample=self.drain_barrier.end_sample)
                self.state.acknowledge_drain(snapshot.generation)
                self.drain_barrier.acknowledge()
            return GeneratedAoBlock(sample, output.copy(), generated_generation, stage)

    def enqueue_local_account(self, pulse_id: str, accounted_until: int,
                              finalized_end: int | None = None) -> None:
        try:
            self._local_account_queue.put_nowait((str(pulse_id), int(accounted_until),
                                                  None if finalized_end is None else int(finalized_end)))
        except queue.Full:
            self.state.fault("AO local-accounting acknowledgement queue overflow")

    def _publish_pulse_outcomes(self, outcomes: tuple[PulseAoOutcome, ...]) -> None:
        if self.pulse_outcome is not None:
            for outcome in outcomes:
                self.pulse_outcome(outcome)

    def _cancel_submission(self, target: int, value: np.ndarray, generation: int,
                           events: tuple[Any, ...], reason: str,
                           plans: tuple[SafetyAdmittedPulsePlan, ...] = ()) -> None:
        self._publish_pulse_outcomes(self.lifecycle.plan_outcomes(
            plans, events, "cancelled", reason))
        self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
            target, (value, int(generation), tuple(events)), self.config.chunk_size,
            "cancelled", reason))

    def _drain_local_accounts_locked(self) -> None:
        while True:
            try:
                pulse_id, accounted_until, finalized_end = self._local_account_queue.get_nowait()
            except queue.Empty:
                break
            self.lifecycle.acknowledge_local(pulse_id, accounted_until, finalized_end)
        self.lifecycle.retire_generated(self.generated_sample_count, self.config.chunk_size)

    def _service_refill_locked(self) -> None:
        """Perform one host-side refill after AO time has advanced."""
        self._drain_local_accounts_locked()
        chunk = self.config.chunk_size
        snapshot = self.state.snapshot()
        generated = self.generated_sample_count
        if snapshot.generation != self._generation:
            old = self._generation
            self._generation = snapshot.generation
            self.drain_barrier.begin(snapshot.generation, generated)
            for pulse_id, committed in self._committed_pulse_samples.items():
                if committed:
                    self.drain_barrier.preserve_until(self._pulse_exclusive_ends[pulse_id])
            cancelled, preserved = self.lifecycle.switch(old)
            self.stats["cancelled_blocks"] += len(cancelled)
            for _, (_, _, events) in preserved:
                for event in events:
                    self.drain_barrier.preserve_until(self._pulse_exclusive_ends[event.pulse_id])
            if self.recorder is not None:
                for stage, groups in (("cancelled", cancelled), ("tail_preserved", preserved)):
                    for block, (waveform, _, events) in groups:
                        record_sparse_ao_outcome(self.recorder, sample_index=block * chunk,
                            generation=old, stage=stage, controller=snapshot.controller,
                            waveform=waveform, events=events,
                            reason="generation changed before AO write")
            for block, entry in cancelled:
                self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                    block, entry, chunk, "cancelled", "generation changed before AO reservation"))
        if snapshot.fault is not None and self.commands:
            pending_fault_commands = tuple(self.commands.items())
            self.commands.clear()
            self.stats["cancelled_blocks"] += len(pending_fault_commands)
            for block, entry in pending_fault_commands:
                if block < math.ceil(generated / chunk):
                    self.stats["late_commands"] += 1
                if self.lifecycle.has_committed_pulse(entry[2]):
                    self.stats["pulse_tail_misses"] += 1
                    for event in entry[2]:
                        if self.recorder is not None:
                            self.recorder.record_action_stage(
                                sample_index=event.target_onset_sample_index,
                                generation=event.generation, stage="tail_missed",
                                controller=snapshot.controller, request_id=event.pulse_id,
                                source_sample_index=event.source_onset_sample_index,
                                latest_sample_index=event.latest_sample_index,
                                target_sample_index=event.target_onset_sample_index,
                                reason="latched fault cancelled a partly committed pulse tail")
                if self.ao_outcome is not None:
                    self.ao_outcome(entry[1], False, "latched fault cancelled pending AO command")
                record_sparse_ao_outcome(self.recorder, sample_index=block * chunk,
                    generation=entry[1], stage="cancelled", controller=snapshot.controller,
                    waveform=entry[0], events=entry[2],
                    reason="latched fault cancelled pending AO command")
                self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                    block, entry, chunk, "cancelled", "latched fault before AO reservation"))
        frontier = math.ceil(generated / chunk)
        if self._next_write_block < frontier:
            # A starved host cannot retroactively fill target blocks already
            # generated as zeros. Retire those commands as late and continue
            # from the current hardware sample frontier.
            for block in tuple(self.commands):
                if block < frontier:
                    entry = self.commands.pop(block)
                    self.stats["late_commands"] += 1
                    missed_committed_tail = self.lifecycle.has_committed_pulse(entry[2])
                    if missed_committed_tail:
                        self.stats["pulse_tail_misses"] += 1
                        self.state.fault("partly committed pulse tail missed its original AO samples")
                        if self.recorder is not None:
                            for event in entry[2]:
                                if self.lifecycle.committed_pulse_samples.get(event.pulse_id, 0) > 0:
                                    self.recorder.record_action_stage(
                                        sample_index=event.target_onset_sample_index,
                                        generation=event.generation, stage="tail_missed",
                                        controller=snapshot.controller, request_id=event.pulse_id,
                                        source_sample_index=event.source_onset_sample_index,
                                        latest_sample_index=event.latest_sample_index,
                                        target_sample_index=event.target_onset_sample_index,
                                        reason="host stall elapsed the original target of a committed pulse tail")
                    if self.ao_outcome is not None:
                        self.ao_outcome(entry[1], False,
                                        "target samples elapsed before the host scheduler serviced AO")
                    record_sparse_ao_outcome(self.recorder, sample_index=block * chunk,
                        generation=entry[1], stage="late", controller=snapshot.controller,
                        waveform=entry[0], events=entry[2],
                        reason="target samples elapsed before the host scheduler serviced AO")
            self._next_write_block = frontier
        queued = self._next_write_block * chunk - generated
        deficit = max(0, math.ceil((self.config.ao_lead_samples - queued) / chunk))
        if not deficit or queued > self.config.ao_deadline_samples:
            if self.drain_barrier.drained(snapshot.generation, generated):
                record_drain_ack(self.recorder, sample_index=generated,
                    generation=snapshot.generation, controller=snapshot.controller,
                    end_sample=self.drain_barrier.end_sample)
                self.state.acknowledge_drain(snapshot.generation)
                self.drain_barrier.acknowledge()
            return

        reservations = []
        for block in range(self._next_write_block, self._next_write_block + deficit):
            pending = self.commands.get(block)
            if pending is None or not self.lifecycle.eligible(
                    pending, snapshot.generation, snapshot.transition_pending):
                break
            self.commands.pop(block, None)
            reservations.append((block, pending))
        missing = deficit - len(reservations)
        producer_running = (snapshot.mode == "closed-loop" and snapshot.acquiring
                            and not snapshot.transition_pending and snapshot.fault is None)
        urgent_missing = (missing > 0 and self.lifecycle.missing_refill_is_urgent(
            self._next_write_block, len(reservations), generated, chunk,
            self.config.ao_deadline_samples))
        active_output = producer_running and snapshot.armed and snapshot.stim_mode != "off"
        active_miss = urgent_missing and active_output
        if active_miss:
            self.stats["active_demand_misses"] += 1
            self.state.fault("simulated AO active deadline missed; refill replaced with zeros")
        defer_missing = missing > 0 and producer_running and not urgent_missing
        if defer_missing:
            # Commit only the contiguous submitted prefix. The next processing
            # block can fill the horizon before it is urgent.
            refill = reservations
        else:
            refill = reservations + [(block, None) for block in
                                     range(self._next_write_block + len(reservations),
                                           self._next_write_block + deficit)]

        for block, pending in refill:
            original_pending = pending
            if self.state.snapshot().fault is not None:
                if pending is not None:
                    self.stats["cancelled_blocks"] += 1
                    if self.ao_outcome is not None:
                        self.ao_outcome(pending[1], False, "latched fault cancelled pending AO command")
                command = np.zeros(chunk, dtype=np.float64)
                generation, events, action_stage = snapshot.generation, (), "zero_substituted"
                self.stats["zero_substitutions"] += 1
                pending = None
            elif pending is not None and not active_miss:
                command, generation, events = pending
                action_stage = "tail_preserved" if generation != snapshot.generation else "ao_committed"
            elif pending is not None:
                _, generation, events = pending
                command = np.zeros(chunk, dtype=np.float64)
                action_stage = "zero_substituted"
            else:
                command = np.zeros(chunk, dtype=np.float64)
                generation, events, action_stage = snapshot.generation, (), "zero_substituted"
                if not active_miss:
                    self.stats["zero_substitutions"] += 1
            self._committed_output[block] = (command.copy(), generation, tuple(events), action_stage)
            self.drain_barrier.committed(block * chunk, [command], chunk)
            self._next_write_block += 1
            self.stats["committed_blocks"] += 1
            if action_stage != "zero_substituted":
                self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                    block, original_pending, chunk, "reserved", "simulated AO reservation"))
                self.lifecycle.committed(events, self.config.sample_rate)
                self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                    block, original_pending, chunk, "committed", "simulated AO block committed"))
                if any(getattr(event, "pulse_id", None) for event in events):
                    self.lifecycle.record_owned(block, command, generation, events)
            for event in events if action_stage != "zero_substituted" else ():
                if event.rendered_sample_count:
                    self.stats["pulse_committed_samples"] += event.rendered_sample_count
                    self.drain_barrier.preserve_until(self._pulse_exclusive_ends[event.pulse_id])
                    if self.commit_event is not None and self.pulse_outcome is None:
                        self.commit_event(event.pulse_id, event.rendered_sample_count)
            if self.ao_outcome is not None:
                self.ao_outcome(generation, action_stage in {"ao_committed", "tail_preserved"}, action_stage)
            if action_stage != "zero_substituted":
                record_sparse_ao_outcome(self.recorder, sample_index=block * chunk,
                    generation=generation, stage=action_stage, controller=snapshot.controller,
                    waveform=command, events=events, reason="simulated AO write committed")
            elif active_miss or self.state.snapshot().fault is not None:
                original_events = original_pending[2] if original_pending is not None else ()
                original_waveform = original_pending[0] if original_pending is not None else None
                terminal_stage = ("zero_substituted" if active_miss else
                                  "cancelled" if original_pending is not None else "zero_substituted")
                record_sparse_ao_outcome(self.recorder, sample_index=block * chunk,
                    generation=generation, stage=terminal_stage, controller=snapshot.controller,
                    waveform=original_waveform, events=original_events,
                    reason="faulted AO refill committed as safe zero",
                    confirmed_zero_sample_count=(chunk if terminal_stage == "zero_substituted" else 0))
                if original_pending is not None:
                    self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                        block, original_pending, chunk, "cancelled", "AO block replaced with safe zero"))
        if self.drain_barrier.drained(snapshot.generation, generated):
            record_drain_ack(self.recorder, sample_index=generated,
                generation=snapshot.generation, controller=snapshot.controller,
                end_sample=self.drain_barrier.end_sample)
            self.state.acknowledge_drain(snapshot.generation)
            self.drain_barrier.acknowledge()
    def advance_elapsed(self, elapsed_seconds: float) -> tuple[GeneratedAoBlock, ...]:
        """Consume elapsed AO time first, then service the host writer once.

        This models an OS-stalled AO host: it cannot perform historical refills
        during a period in which it was not scheduled. The hardware sample clock
        still consumes only blocks that were committed before the stall.
        """
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError("elapsed_seconds must be finite and non-negative")
        with self.lock:
            self._elapsed_samples += elapsed_seconds * self.config.sample_rate
            block_count = int(self._elapsed_samples // self.config.chunk_size)
            self._elapsed_samples -= block_count * self.config.chunk_size
        generated = tuple(self.advance(service_refill=False) for _ in range(block_count))
        with self.lock:
            self._service_refill_locked()
        return generated

    def stats_snapshot(self) -> dict[str, Any]:
        return {**self.stats, "queue_depth": len(self.commands),
                "generated_sample_count": self.generated_sample_count,
                "barrier_generation": self.drain_barrier.pending_generation,
                "barrier_end_sample": self.drain_barrier.end_sample}


class ScheduledAo:
    """Sole owner of a non-regenerating AO task with proactive safe refills."""

    def __init__(self, config: AppConfig, state: RuntimeState, trigger_terminal: str,
                 recorder: Optional[H5Recorder] = None, commit_event: Any = None,
                 ao_outcome: Any = None, pulse_outcome: Any = None) -> None:
        self.config = config
        self.state = state
        self.trigger_terminal = trigger_terminal
        self.recorder = recorder
        self.commit_event = commit_event
        self.ao_outcome = ao_outcome
        self.pulse_outcome = pulse_outcome
        self.lifecycle = AoCommandLifecycle()
        self.commands = self.lifecycle.commands
        self.command_lock = threading.Lock()
        self._local_account_queue: queue.Queue[tuple[str, int, int | None]] = queue.Queue(maxsize=512)
        self.ready = threading.Event()
        self.clock_started = threading.Event()
        self.stop_requested = threading.Event()
        self.force_safe = threading.Event()
        self.error: Optional[Exception] = None
        self.stats = AoScheduleStats()
        self._next_block = 0
        self._last_generated_sample_count = 0
        self._observed_generation = 0
        self.drain_barrier = AoDrainBarrier()
        self._committed_pulse_samples = self.lifecycle.committed_pulse_samples
        self._pulse_exclusive_ends = self.lifecycle.pulse_exclusive_ends
        self.thread = threading.Thread(target=self._run, name="ao-writer", daemon=True)

    def start(self) -> None:
        self.thread.start()
        if not self.ready.wait(10.0):
            raise RuntimeError("AO scheduler did not become ready")
        if self.error:
            raise RuntimeError(f"AO scheduler setup failed: {self.error}") from self.error

    def notify_clock_started(self) -> None:
        self.clock_started.set()

    def submit(self, target_block: int, command: np.ndarray, generation: Optional[int] = None,
               pulse_events: tuple[Any, ...] = (),
               pulse_plans: tuple[SafetyAdmittedPulsePlan, ...] = ()) -> bool:
        value = np.asarray(command, dtype=np.float64).reshape(-1)
        if value.size != self.config.chunk_size:
            raise ValueError(f"AO command has {value.size} samples; expected {self.config.chunk_size}")
        with self.command_lock:
            generation = self.state.snapshot().generation if generation is None else int(generation)
            late = target_block < self._next_block
            snapshot = self.state.snapshot()
            self._drain_local_accounts_locked()
            reserved_entry = self.lifecycle.reserved_blocks.get(int(target_block))
            if reserved_entry is not None:
                if not np.any(value):
                    return bool(generation != reserved_entry[1] or not snapshot.armed
                                or snapshot.transition_pending or snapshot.fault is not None)
                return bool(np.array_equal(value, reserved_entry[0])
                            and int(generation) == reserved_entry[1])
            if not np.any(value) and int(target_block) in self.lifecycle.owned_blocks:
                owned_generation = self.lifecycle.owned_blocks[int(target_block)][1]
                if (generation != owned_generation or not snapshot.armed
                        or snapshot.transition_pending or snapshot.fault is not None):
                    self.stats.submitted(False)
                    return True
            reconciled = self.lifecycle.reconcile_owned(target_block, value, pulse_events)
            if reconciled is True:
                self.stats.submitted(False)
                with self.stats.lock:
                    self.stats.reconciled_blocks += 1
                self.lifecycle.acknowledge_events(pulse_events)
                self.lifecycle.retire_generated(self._last_generated_sample_count, self.config.chunk_size)
                return True
            if reconciled is False:
                self.stats.submitted(late)
                return False
            if late and not np.any(value) and (not snapshot.armed or snapshot.transition_pending
                                              or snapshot.fault is not None):
                self.stats.submitted(False)
                return True
            self.stats.submitted(late)
            if snapshot.fault is not None:
                self.stats.fault_rejected()
                self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                    target_block, (value, generation, tuple(pulse_events)), self.config.chunk_size,
                    "cancelled", "fault rejected before AO reservation"))
                self._publish_pulse_outcomes(self.lifecycle.plan_outcomes(
                    pulse_plans, pulse_events, "cancelled", "fault rejected before AO reservation"))
                record_sparse_ao_outcome(self.recorder, sample_index=target_block * self.config.chunk_size,
                    generation=generation, stage="rejected", controller=snapshot.controller,
                    waveform=value, events=pulse_events, reason="latched fault rejected AO command")
                if self.ao_outcome is not None:
                    self.ao_outcome(generation, False, "latched fault rejected AO command")
                return False
            if not late and not self.force_safe.is_set() and generation == snapshot.generation:
                self.lifecycle.submit(target_block, value, generation, pulse_events,
                                      chunk_size=self.config.chunk_size, pulse_plans=pulse_plans)
                self.lifecycle.acknowledge_events(pulse_events)
                return True
            record_sparse_ao_outcome(self.recorder, sample_index=target_block * self.config.chunk_size,
                generation=generation, stage="late" if late else "rejected",
                controller=snapshot.controller, waveform=value, events=pulse_events,
                reason="AO target elapsed, generation changed, or scheduler is forced safe")
            self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                target_block, (value, generation, tuple(pulse_events)), self.config.chunk_size,
                "cancelled", "submission rejected before AO reservation"))
            self._publish_pulse_outcomes(self.lifecycle.plan_outcomes(
                pulse_plans, pulse_events, "cancelled", "submission rejected before AO reservation"))
            return False

    def enqueue_local_account(self, pulse_id: str, accounted_until: int,
                              finalized_end: int | None = None) -> None:
        try:
            self._local_account_queue.put_nowait((str(pulse_id), int(accounted_until),
                                                  None if finalized_end is None else int(finalized_end)))
        except queue.Full:
            self.state.fault("AO local-accounting acknowledgement queue overflow")

    def _publish_pulse_outcomes(self, outcomes: tuple[PulseAoOutcome, ...]) -> None:
        if self.pulse_outcome is not None:
            for outcome in outcomes:
                self.pulse_outcome(outcome)

    def _drain_local_accounts_locked(self) -> None:
        while True:
            try:
                pulse_id, accounted_until, finalized_end = self._local_account_queue.get_nowait()
            except queue.Empty:
                break
            self.lifecycle.acknowledge_local(pulse_id, accounted_until, finalized_end)
        self.lifecycle.retire_generated(self._last_generated_sample_count, self.config.chunk_size)

    def request_safe_zero(self) -> None:
        self.force_safe.set()
        with self.command_lock:
            cancelled = tuple((target, entry) for target, entry in self.commands.items()
                              if target not in self.lifecycle.reserved_blocks)
            for target, _ in cancelled:
                self.commands.pop(target, None)
        for target, entry in cancelled:
            self.stats.cancelled()
            self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                target, entry, self.config.chunk_size, "cancelled",
                "safe-zero request cancelled before reservation"))
            record_sparse_ao_outcome(self.recorder, sample_index=target * self.config.chunk_size,
                generation=entry[1], stage="cancelled", controller=self.state.snapshot().controller,
                waveform=entry[0], events=entry[2],
                reason="latched fault or stop cancelled pending AO command")
            if self.ao_outcome is not None:
                self.ao_outcome(entry[1], False, "latched fault or stop cancelled pending AO command")

    def stop(self) -> None:
        self.request_safe_zero()
        self.stop_requested.set()
        self.clock_started.set()
        self.thread.join(5.0)
        if self.thread.is_alive():
            message = "AO writer did not stop within 5 seconds; waiting before final outcome drain"
            LOG.critical(message)
            self.state.fault(message)
            self.request_safe_zero()
            # Keep ownership and the recorder with this thread until its last
            # possible write/outcome has resolved.
            self.thread.join()
        self._force_zero()

    def _take(self, target: int) -> Optional[np.ndarray]:
        if self.force_safe.is_set():
            return None
        with self.command_lock:
            return self.commands.pop(target, None)

    def _take_contiguous(self, first_target: int, maximum: int, generation: int) -> list[tuple[int, np.ndarray, int, tuple[Any, ...]]]:
        """Reserve current-generation commands without removing them before write success."""
        if self.force_safe.is_set():
            return []
        with self.command_lock:
            blocks: list[tuple[int, np.ndarray, int, tuple[Any, ...]]] = []
            for target in range(first_target, first_target + maximum):
                entry = self.commands.get(target)
                if entry is None:
                    break
                if not self.lifecycle.eligible(entry, generation, self.state.snapshot().transition_pending):
                    break
                self.lifecycle.mark_reserved(target, entry, self.config.chunk_size)
                self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                    target, entry, self.config.chunk_size, "reserved",
                    "NI write reserved before driver call"))
                blocks.append((target, entry[0], entry[1], entry[2]))
            return blocks

    def _discard_committed_commands(self) -> None:
        """Remove commands whose output positions were already committed."""
        with self.command_lock:
            stale = [target for target in self.commands if target < self._next_block]
            for target in stale:
                self.commands.pop(target, None)

    def _settle_reserved_write(self, reserved: list[tuple[int, np.ndarray, int, tuple[Any, ...]]],
                               first_target: int, chunk: int, written_samples: int,
                               *, unknown_reason: str | None = None) -> None:
        """Apply exact scheduler outcomes for the accepted prefix of one NI write."""
        for target, block, generation, events in reserved:
            block_start = int(target) * int(chunk)
            offset = (int(target) - int(first_target)) * int(chunk)
            committed_in_block = min(int(chunk), max(0, int(written_samples) - offset))
            entry = self.lifecycle.reserved_blocks.get(target, (block, generation, events))
            if committed_in_block:
                self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                    target, entry, chunk, "committed", "NI writer accepted this sample prefix",
                    sample_start=block_start, sample_end=block_start + committed_in_block))
                self.lifecycle.committed(events, self.config.sample_rate,
                    target_block=target, chunk_size=chunk, committed_samples=committed_in_block)
                pulse_count = 0
                for event in events:
                    if not getattr(event, "pulse_id", None):
                        continue
                    start = self.lifecycle.pulse_target_onset.get(
                        event.pulse_id, int(event.target_onset_sample_index))
                    end = start + self.lifecycle.pulse_waveform_size.get(
                        event.pulse_id, int(event.rendered_sample_count))
                    pulse_count += max(0, min(block_start + committed_in_block, end)
                                       - max(block_start, start))
                with self.stats.lock:
                    self.stats.pulse_committed_samples += pulse_count
                if committed_in_block == chunk:
                    self.lifecycle.record_owned(target, block, generation, events)
            if committed_in_block < chunk and unknown_reason is not None:
                self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                    target, entry, chunk, "write_unknown", unknown_reason,
                    sample_start=block_start + committed_in_block,
                    sample_end=block_start + chunk))
            self.lifecycle.release_reservation(target)
            if self.commit_event is not None and self.pulse_outcome is None and committed_in_block:
                for event in events:
                    if getattr(event, "pulse_id", None):
                        start = self.lifecycle.pulse_target_onset.get(
                            event.pulse_id, int(event.target_onset_sample_index))
                        end = start + self.lifecycle.pulse_waveform_size.get(
                            event.pulse_id, int(event.rendered_sample_count))
                        count_samples = max(0, min(block_start + committed_in_block, end)
                                            - max(block_start, start))
                        if count_samples:
                            self.commit_event(event.pulse_id, count_samples)

    @staticmethod
    def _reported_written_count(error: BaseException, submitted: int) -> int | None:
        value = getattr(error, "samps_per_chan_written", None)
        if isinstance(value, bool) or value is None:
            return None
        try:
            count_samples = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return count_samples if 0 <= count_samples <= submitted else None

    def _run(self) -> None:
        chunk = self.config.chunk_size
        lead_samples = self.config.ao_lead_samples
        deadline_samples = self.config.ao_deadline_samples
        last_loop_ns = time.perf_counter_ns()
        try:
            with nidaqmx.Task("echo-chamber-ao") as task:
                task.ao_channels.add_ao_voltage_chan(
                    self.config.physical_ao_channel,
                    min_val=-self.config.safety.max_command_v,
                    max_val=self.config.safety.max_command_v,
                )
                task.timing.cfg_samp_clk_timing(
                    self.config.sample_rate,
                    source=f"/{self.config.device}/ai/SampleClock",
                    sample_mode=AcquisitionType.CONTINUOUS,
                    samps_per_chan=lead_samples * 2,
                )
                task.out_stream.regen_mode = RegenerationMode.DONT_ALLOW_REGENERATION
                # ``OutStream`` exposes the output-buffer setting as a
                # property in nidaqmx-python; it has no cfg_output_buffer()
                # method.
                task.out_stream.output_buf_size = lead_samples * 2
                task.triggers.start_trigger.cfg_dig_edge_start_trig(self.trigger_terminal)
                writer = AnalogSingleChannelWriter(task.out_stream, auto_start=False)
                initial_written = writer.write_many_sample(
                    np.zeros(lead_samples, dtype=np.float64), timeout=5.0)
                if (isinstance(initial_written, (bool, np.bool_))
                        or not isinstance(initial_written, (int, np.integer))
                        or int(initial_written) != lead_samples):
                    raise RuntimeError(
                        f"NI initial-zero write accepted {initial_written!r} of {lead_samples} samples")
                self._next_block = self.config.ao_lead_chunks
                task.start()
                self.ready.set()
                self.clock_started.wait()

                while not self.stop_requested.is_set():
                    now_ns = time.perf_counter_ns()
                    pause_ms = (now_ns - last_loop_ns) / 1e6
                    last_loop_ns = now_ns
                    generated = int(task.out_stream.total_samp_per_chan_generated)
                    self._last_generated_sample_count = generated
                    with self.command_lock:
                        self._drain_local_accounts_locked()
                    snapshot = self.state.snapshot()
                    if snapshot.fault is not None and not self.force_safe.is_set():
                        # A latched fault is stronger than a recoverable mode
                        # transition: discard all not-yet-written commands,
                        # including whole-pulse plans and preserved tails.
                        self.request_safe_zero()
                    if snapshot.generation != self._observed_generation:
                        old_generation = self._observed_generation
                        self._observed_generation = snapshot.generation
                        self.drain_barrier.begin(snapshot.generation, generated)
                        for pulse_id, committed in self._committed_pulse_samples.items():
                            if committed:
                                self.drain_barrier.preserve_until(self._pulse_exclusive_ends[pulse_id])
                        with self.command_lock:
                            cancelled, preserved = self.lifecycle.switch(old_generation)
                        for target_block, entry in cancelled:
                            self._publish_pulse_outcomes(self.lifecycle.pulse_outcomes(
                                target_block, entry, chunk, "cancelled",
                                "generation changed before NI reservation"))
                        for _, (_, _, events) in preserved:
                            for event in events:
                                self.drain_barrier.preserve_until(self._pulse_exclusive_ends[event.pulse_id])
                        if self.recorder is not None:
                            for stage, groups in (("cancelled", cancelled), ("tail_preserved", preserved)):
                                for target_block, (waveform, _, events) in groups:
                                    record_sparse_ao_outcome(self.recorder,
                                        sample_index=target_block * chunk, generation=old_generation,
                                        stage=stage, controller=snapshot.controller, waveform=waveform,
                                        events=events, reason="generation transition before AO output")
                    queued = self._next_block * chunk - generated
                    deficit_blocks = max(0, math.ceil((lead_samples - queued) / chunk))
                    if deficit_blocks and (queued <= deadline_samples or self.force_safe.is_set()):
                        first_target = self._next_block
                        reserved = self._take_contiguous(first_target, deficit_blocks, snapshot.generation)
                        refill = [value for _, value, _, _ in reserved]
                        latest_state = self.state.snapshot()
                        active_output = (
                            not self.force_safe.is_set()
                            and latest_state.generation == snapshot.generation
                            and not latest_state.transition_pending
                            and latest_state.acquiring
                            and latest_state.mode == "closed-loop"
                            and latest_state.armed
                            and latest_state.stim_mode != "off"
                        )
                        missing_count = deficit_blocks - len(refill)
                        zero_count = missing_count
                        urgent_missing = (
                            missing_count > 0
                            and active_output
                            and self.lifecycle.missing_refill_is_urgent(
                                first_target, len(reserved), generated, chunk, deadline_samples)
                        )
                        active_miss = urgent_missing and active_output
                        defer_missing = missing_count > 0 and active_output and not urgent_missing
                        if zero_count and not defer_missing:
                            # This is the a215905 policy for open-loop and
                            # disarmed operation: complete the refill now with
                            # explicit safe zeros. Armed output keeps the newer
                            # pulse-suffix guard until its true deadline.
                            refill.extend(np.zeros(chunk, dtype=np.float64) for _ in range(zero_count))
                        elif defer_missing:
                            zero_count = 0

                        if refill:
                            zeroed_reserved: list[tuple[int, np.ndarray, int, tuple[Any, ...]]] = []
                            fault_before_write = self.state.snapshot().fault is not None
                            if active_miss or fault_before_write:
                                # Once an active command misses its deadline,
                                # the complete refill and every future command
                                # are forced safe before the fault is published.
                                self.request_safe_zero()
                                refill = [np.zeros_like(block) for block in refill]
                                zero_count = len(refill)
                                zeroed_reserved = reserved
                                for target_block, _, _, _ in zeroed_reserved:
                                    entry = self.lifecycle.reserved_blocks.get(target_block)
                                    if entry is not None:
                                        self._publish_pulse_outcomes(self.lifecycle.mark_terminal(
                                            target_block, entry, chunk, "cancelled",
                                            "reserved pulse range replaced with safe zeros"))
                                reserved = []
                            write_started = time.perf_counter_ns()
                            waveform = np.concatenate(refill)
                            total_samples = waveform.size
                            try:
                                written_value = writer.write_many_sample(waveform, timeout=0.5)
                            except Exception as write_error:
                                reported = self._reported_written_count(write_error, total_samples)
                                if reported is None:
                                    reported = 0
                                self._settle_reserved_write(
                                    reserved, first_target, chunk, reported,
                                    unknown_reason=(f"NI write failed; remainder state unknown: "
                                                    f"{type(write_error).__name__}"),
                                )
                                if reported:
                                    written_prefix = waveform[:reported]
                                    self.drain_barrier.committed_samples(first_target * chunk, written_prefix)
                                raise
                            if (isinstance(written_value, (bool, np.bool_))
                                    or not isinstance(written_value, (int, np.integer))):
                                written_count = -1
                            else:
                                written_count = int(written_value)
                            if written_count < 0 or written_count > total_samples:
                                written_count = 0
                            if written_count != total_samples:
                                # Partial/ambiguous write results never report
                                # a full-block zero extent to the sparse recorder.
                                self._settle_reserved_write(
                                    reserved, first_target, chunk, written_count,
                                    unknown_reason="NI writer returned a short sample count; remainder state unknown",
                                )
                                if written_count:
                                    written_prefix = waveform[:written_count]
                                    self.drain_barrier.committed_samples(first_target * chunk, written_prefix)
                                self.state.fault(
                                    f"NI writer accepted {written_count} of {total_samples} requested samples")
                                raise RuntimeError(
                                    f"NI writer accepted {written_count} of {total_samples} requested samples")
                            write_ms = (time.perf_counter_ns() - write_started) / 1e6
                            self.drain_barrier.committed_samples(
                                first_target * chunk, waveform)
                            self._settle_reserved_write(reserved, first_target, chunk, total_samples)
                            for _, _, _, events in reserved:
                                for event in events:
                                    if event.rendered_sample_count:
                                        self.drain_barrier.preserve_until(
                                            self._pulse_exclusive_ends[event.pulse_id])
                            with self.command_lock:
                                for target, block, _, _ in reserved:
                                    current = self.commands.get(target)
                                    if current is not None and current[0] is block:
                                        self.commands.pop(target, None)
                                    self.lifecycle.reserved_blocks.pop(target, None)
                            if self.recorder is not None:
                                for offset, block in enumerate(refill):
                                    target = first_target + offset
                                    if not active_miss and not fault_before_write and offset < len(reserved):
                                        _, command, stage_generation, events = reserved[offset]
                                        record_sparse_ao_outcome(self.recorder, sample_index=target * chunk,
                                            generation=stage_generation, stage="ao_committed",
                                            controller=snapshot.controller, waveform=command, events=events,
                                            reason="NI writer accepted AO samples")
                                    elif active_miss or fault_before_write:
                                        # This branch is reached only after the
                                        # full concatenated refill was accepted;
                                        # the source above replaced every block
                                        # with exact zero arrays before writing.
                                        rejected = (zeroed_reserved[offset]
                                                    if offset < len(zeroed_reserved) else None)
                                        # Reserved pulse IDs were already
                                        # finalized as cancelled by
                                        # request_safe_zero. Record the block
                                        # substitution without duplicating a
                                        # second pulse terminal state.
                                        events = ()
                                        command = None
                                        record_sparse_ao_outcome(self.recorder, sample_index=target * chunk,
                                            generation=rejected[2] if rejected is not None else snapshot.generation,
                                            stage="zero_substituted", controller=snapshot.controller,
                                            waveform=command, events=events,
                                            reason="faulted refill was written as safe zero",
                                            confirmed_zero_sample_count=chunk)
                            if self.ao_outcome is not None:
                                for offset in range(len(refill)):
                                    submitted = not active_miss and not fault_before_write and offset < len(reserved)
                                    if (active_miss or fault_before_write) and offset < len(zeroed_reserved):
                                        # request_safe_zero already delivered the
                                        # rejection for this reserved command.
                                        continue
                                    generation = reserved[offset][2] if submitted else snapshot.generation
                                    self.ao_outcome(generation, submitted,
                                                    "AO writer accepted command" if submitted else
                                                    ("latched fault cancelled reserved AO command"
                                                     if fault_before_write else "zero substituted"))
                            self._next_block += len(refill)
                            self._discard_committed_commands()
                            self.stats.refill(queued, zero_count, write_ms, pause_ms)
                            if zero_count:
                                LOG.warning(
                                    "AO deadline substituted %d safe block(s), first target=%d, queued=%d samples",
                                    zero_count, first_target, queued,
                                )
                            if active_miss:
                                self.state.fault(
                                    "AO command missed its derived half-lead deadline; safe zeros were written"
                                )
                            if self.drain_barrier.drained(snapshot.generation, generated):
                                record_drain_ack(self.recorder, sample_index=generated,
                                    generation=snapshot.generation, controller=snapshot.controller,
                                    end_sample=self.drain_barrier.end_sample)
                                self.state.acknowledge_drain(snapshot.generation)
                                self.drain_barrier.acknowledge()
                    time.sleep(min(0.001, chunk / self.config.sample_rate / 8))
        except Exception as exc:
            self.error = exc
            LOG.error("AO scheduler failed: %s\n%s", exc, traceback.format_exc())
            self.state.fault(f"AO scheduler failure: {type(exc).__name__}: {exc}")
        finally:
            self.ready.set()

    def _force_zero(self) -> None:
        try:
            with nidaqmx.Task("echo-chamber-ao-zero") as task:
                task.ao_channels.add_ao_voltage_chan(
                    self.config.physical_ao_channel,
                    min_val=-self.config.safety.max_command_v,
                    max_val=self.config.safety.max_command_v,
                )
                task.write(0.0, auto_start=True)
        except Exception:
            LOG.exception("Could not explicitly return AO to zero")


@dataclass(frozen=True)
class InputBatch:
    sample_index: int
    values: np.ndarray
    read_ms: float
    received_ns: int
    unread_samples: int | None = None


class FinitePulseAo:
    """One finite pulse at a time. Only this worker touches the NI output."""

    def __init__(self, config, state, publish):
        self.config, self.state, self.publish = config, state, publish
        self._pending = queue.Queue(maxsize=1)
        self._slot = threading.BoundedSemaphore(1)
        self._stop = threading.Event()
        self._safe = threading.Event()
        self._last_start = None
        self._cached_task = contextlib.ExitStack()
        self._cached_key = None
        self._cached_waveform = None
        self._cached_handle = None
        self._edge_task = None
        self._edge_armed = False
        self._edge_generated = 0
        self._thread = threading.Thread(target=self._run, name="finite-ao", daemon=True)

    def _channel(self, task):
        limit = self.config.safety.max_command_v
        task.ao_channels.add_ao_voltage_chan(
            self.config.physical_ao_channel, min_val=-limit, max_val=limit)

    def _zero(self):
        with nidaqmx.Task("echo-chamber-ao-idle") as task:
            self._channel(task)
            task.write(0.0, auto_start=True)

    def _clear_cached_task(self):
        self._edge_armed = False
        self._edge_task = None
        self._cached_key = self._cached_waveform = self._cached_handle = None
        self.state.mark_waveform_loaded(None)
        self._cached_task.close()

    def _load_waveform(self, task, samples):
        self._channel(task)
        waveform = np.append(samples, 0.0)
        task.timing.cfg_samp_clk_timing(
            self.config.sample_rate, sample_mode=AcquisitionType.FINITE,
            samps_per_chan=waveform.size)
        task.out_stream.regen_mode = RegenerationMode.ALLOW_REGENERATION
        if self.config.bench_ao_edge:
            _, terminal = self.config.bench_ao_edge
            trigger = task.triggers.start_trigger
            trigger.cfg_dig_edge_start_trig(f"/{self.config.device}/{terminal}")
            trigger.retriggerable = True
        writer = AnalogSingleChannelWriter(task.out_stream, auto_start=False)
        begin = time.perf_counter_ns()
        if writer.write_many_sample(waveform, timeout=0.1) != waveform.size:
            raise RuntimeError("NI accepted only part of the finite pulse")
        return begin, time.perf_counter_ns()

    def _prepare_waveform(self, snapshot):
        key = snapshot.waveform_key
        if key == self._cached_key:
            if not snapshot.output_ready:
                self.state.mark_waveform_loaded(key)
            return
        self._clear_cached_task()
        amplitude, duration_ms, polarity = key
        if not amplitude:
            self._cached_key = key
            self.state.mark_waveform_loaded(key)
            return
        size = max(1, round(duration_ms * self.config.sample_rate / 1000))
        samples = np.full(size, amplitude if polarity == "active_high" else -amplitude)
        with contextlib.ExitStack() as stack:
            edge_task = None
            if self.config.bench_ao_edge:
                line, _ = self.config.bench_ao_edge
                edge_task = stack.enter_context(nidaqmx.Task("echo-chamber-ao-edge"))
                edge_task.do_channels.add_do_chan(f"{self.config.device}/{line}")
                edge_task.write(False, auto_start=True)
            task = stack.enter_context(nidaqmx.Task("echo-chamber-ao-pulse"))
            begin, end = self._load_waveform(task, samples)
            self._cached_task = stack.pop_all()
            self._cached_handle = task
            self._cached_key = key
            self._cached_waveform = samples
            self._edge_task = edge_task
        self.state.mark_waveform_loaded(key)
        LOG.info("Finite AO waveform loaded: level=%g V duration=%g ms polarity=%s upload_ms=%.3f",
                 amplitude, duration_ms, polarity, (end - begin) / 1e6)

    def start(self):
        self._zero()
        self._thread.start()

    def request_safe_zero(self):
        self._safe.set()

    def stop(self):
        self.request_safe_zero()
        self._stop.set()
        self._thread.join()

    def _allowed(self, state, generation):
        return (not self._safe.is_set() and state.running and state.acquiring
                and state.mode == "closed-loop" and state.armed
                and not state.transition_pending and state.fault is None
                and state.generation == generation)

    def _outcome(self, plan, controller, status, reason):
        self.publish(PulseAoOutcome(
            plan.pulse_id, plan.generation, plan.target_onset_sample_index,
            plan.target_onset_sample_index + plan.waveform_v.size, status, reason,
            plan.source_onset_sample_index, plan.target_onset_sample_index,
            plan.latest_sample_index, controller))

    def submit(self, plan, *, received_ns=None, processing_started_ns=None, unread_samples=None):
        submitted_ns = time.perf_counter_ns()
        snapshot = self.state.snapshot()
        if not self._allowed(snapshot, plan.generation) or not self._slot.acquire(blocking=False):
            self._outcome(plan, snapshot.controller, "cancelled", "finite AO busy or not armed")
            return
        self._pending.put_nowait((plan, snapshot.controller, received_ns,
                                  processing_started_ns, submitted_ns, unread_samples))

    def _run(self):
        while not self._stop.is_set() or not self._pending.empty():
            try:
                plan, controller, received_ns, processing_started_ns, submitted_ns, unread_samples = (
                    self._pending.get(timeout=0.005))
            except queue.Empty:
                snapshot = self.state.snapshot()
                try:
                    if self._safe.is_set() or snapshot.fault is not None or not snapshot.acquiring:
                        if self._cached_key is not None:
                            self._clear_cached_task()
                    elif not snapshot.armed:
                        if self._edge_armed:
                            self._cached_handle.stop()
                            self._edge_armed = False
                        self._prepare_waveform(snapshot)
                except Exception as exc:
                    self.state.fault(f"Could not prepare finite AO waveform: {exc}")
                    LOG.exception("Could not prepare finite AO waveform")
                    with contextlib.suppress(Exception):
                        self._clear_cached_task()
                if snapshot.transition_pending and snapshot.fault is None:
                    self.state.acknowledge_drain(snapshot.generation)
                continue
            launched = False
            picked_ns = time.perf_counter_ns()
            upload_ns = uploaded_ns = start_ns = started_ns = None
            reused = False
            status, reason = "cancelled", "finite AO disarmed before start"
            try:
                if self._allowed(self.state.snapshot(), plan.generation):
                    with self.state._lock:
                        snapshot = self.state.snapshot()
                        if not self._allowed(snapshot, plan.generation):
                            continue
                        if (self._last_start is not None and
                                time.monotonic() - self._last_start < snapshot.trigger_refractory_s):
                            reason = "finite AO minimum onset-to-onset interval"
                            continue
                        task = self._cached_handle
                        if (task is None or self._cached_key != snapshot.waveform_key
                                or not np.array_equal(self._cached_waveform, plan.waveform_v)):
                            raise RuntimeError("pulse does not match the loaded Advanced Settings waveform")
                        reused = True
                        if self._edge_task is not None and not self._edge_armed:
                            task.start()  # Arm the finite engine, without sending an edge.
                            self._edge_armed = True
                            self._edge_generated = int(task.out_stream.total_samp_per_chan_generated)
                        self._outcome(plan, controller, "reserved", "finite AO start pending")
                        launched = True  # Start failure may leave output status unknown.
                        start_ns = time.perf_counter_ns()
                        if self._edge_task is None:
                            task.start()
                        else:
                            self._edge_task.write(True, timeout=0.1)
                        started_ns = time.perf_counter_ns()
                        # Host-side onset proxy; only loopback can measure the edge.
                        self._last_start = time.monotonic()
                    if launched:
                        deadline = time.monotonic() + (plan.waveform_v.size + 1) / self.config.sample_rate + 0.5
                        expected = self._edge_generated + plan.waveform_v.size + 1
                        while True:
                            if self._edge_task is None:
                                done = task.is_task_done()
                            else:
                                generated = int(task.out_stream.total_samp_per_chan_generated)
                                if generated > expected:
                                    raise RuntimeError("More than one finite waveform generated for an edge")
                                done = generated == expected
                            if done:
                                if self._edge_task is None:
                                    task.stop()
                                else:
                                    self._edge_task.write(False, timeout=0.1)
                                    self._edge_generated = expected
                                status, reason = "committed", "NI finite task completed; physical onset unmeasured"
                                break
                            if not self._allowed(self.state.snapshot(), plan.generation):
                                task.stop()
                                status, reason = "write_unknown", "finite pulse interrupted"
                                break
                            if time.monotonic() >= deadline:
                                raise TimeoutError("finite AO pulse did not complete")
                            time.sleep(0.001)
            except Exception as exc:
                status = "write_unknown" if launched else "cancelled"
                reason = f"finite AO failed: {exc}"
                self.state.fault(reason)
                LOG.exception("Finite AO pulse failed")
            finally:
                try:
                    if status == "write_unknown" or self.state.snapshot().fault is not None:
                        try:
                            try:
                                if self._edge_task is not None:
                                    self._edge_task.write(False, timeout=0.1)
                            finally:
                                self._clear_cached_task()
                        finally:
                            if launched:
                                self._zero()
                except Exception as exc:
                    self.state.fault(f"Could not return finite AO to zero: {exc}")
                    LOG.exception("Could not return finite AO to zero")
                finally:
                    self._outcome(plan, controller, status, reason)
                    self._slot.release()
                    if received_ns is not None:
                        LOG.info(
                            "AO timing pulse=%s source_sample=%d status=%s "
                            "ai_received_ns=%s processing_started_ns=%s submitted_ns=%s "
                            "worker_picked_ns=%s upload_begin_ns=%s upload_end_ns=%s "
                            "ni_start_begin_ns=%s ni_start_end_ns=%s reused=%s ai_unread_samples=%s",
                            plan.pulse_id, plan.source_onset_sample_index, status,
                            received_ns, processing_started_ns, submitted_ns,
                            picked_ns, upload_ns, uploaded_ns, start_ns, started_ns, reused, unread_samples,
                        )
        try:
            self._clear_cached_task()
        except Exception:
            self.state.fault("Could not close preloaded AO task at shutdown")
            LOG.exception("Could not close preloaded AO task at shutdown")


class RealDaq(BaseDaq):
    """Independent AI reader, processor, and proactive AO scheduling pipeline."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.scheduler: Optional[FinitePulseAo] = None

    def preflight(self) -> dict[str, Any]:
        if not HAS_NIDAQMX:
            raise RuntimeError("nidaqmx and the native NI-DAQmx driver are required")
        system = nidaqmx.system.System.local()
        names = [device.name for device in system.devices]
        if self.config.device not in names:
            raise RuntimeError(f"NI device {self.config.device!r} not found; available={names}")
        device = system.devices[self.config.device]
        available_ai = {channel.name for channel in device.ai_physical_chans}
        available_ao = {channel.name for channel in device.ao_physical_chans}
        missing_ai = set(self.config.physical_ai_channels) - available_ai
        if missing_ai:
            raise RuntimeError(f"missing AI channels: {sorted(missing_ai)}")
        if self.config.physical_ao_channel not in available_ao:
            raise RuntimeError(f"missing AO channel: {self.config.physical_ao_channel}")
        return {
            "device": device.name,
            "product_type": device.product_type,
            "serial_number": getattr(device, "serial_num", None),
            "ai": self.config.physical_ai_channels,
            "ao": self.config.physical_ao_channel,
        }

    def run(self) -> None:
        """Run restartable NI sessions so routing can change without an app restart."""
        while self.state.snapshot().running:
            while self.state.snapshot().running and not self.state.snapshot().acquiring:
                time.sleep(0.05)
            if not self.state.snapshot().running:
                return
            self._run_session()

    def _run_session(self) -> None:
        while self.state.snapshot().running and not self.state.snapshot().acquiring:
            time.sleep(0.05)
        if not self.state.snapshot().running:
            return
        session_hardware_revision = self.state.snapshot().hardware_revision
        info = self.preflight()
        LOG.info("Hardware preflight passed: %s", info)
        terminal_name = {"DIFFERENTIAL": "DIFF", "PSEUDODIFFERENTIAL": "PSEUDO_DIFF"}.get(
            self.config.terminal_config.upper(), self.config.terminal_config.upper()
        )
        terminal = getattr(TerminalConfiguration, terminal_name, None)
        if terminal is None:
            raise ValueError(f"unknown terminal configuration: {self.config.terminal_config}")

        with nidaqmx.Task("echo-chamber-ai") as read_task:
            for channel in self.config.physical_ai_channels:
                read_task.ai_channels.add_ai_voltage_chan(
                    channel, terminal_config=terminal, min_val=self.config.ai_min_v, max_val=self.config.ai_max_v,
                )
            read_task.timing.cfg_samp_clk_timing(
                self.config.sample_rate,
                sample_mode=AcquisitionType.CONTINUOUS,
                samps_per_chan=max(self.config.chunk_size, math.ceil(
                    self.config.sample_rate * self.config.ai_driver_buffer_ms / 1000)),
            )
            reader = AnalogMultiChannelReader(read_task.in_stream)
            input_queue: queue.Queue[InputBatch] = queue.Queue(maxsize=max(
                1, math.ceil(self.config.ai_queue_ms / self.config.processing_block_ms)))
            reader_stop = threading.Event()
            reader_errors: list[Exception] = []
            scheduler = FinitePulseAo(self.config, self.state, self.core.enqueue_ao_outcome)
            self.core.set_local_account_sink(None)
            scheduler.start()
            self.scheduler = scheduler
            try:
                read_task.start()
            except BaseException:
                scheduler.stop()
                self.scheduler = None
                raise

            def ai_reader() -> None:
                # NI sessions can restart while the core and recorder stay alive.
                sample_index = session_first_index
                buffer = np.empty((len(self.config.physical_ai_channels), self.config.chunk_size), dtype=np.float64)
                try:
                    while not reader_stop.is_set() and self.state.snapshot().running:
                        started = time.perf_counter_ns()
                        reader.read_many_sample(
                            buffer,
                            number_of_samples_per_channel=self.config.chunk_size,
                            timeout=max(1.0, 4 * self.config.chunk_size / self.config.sample_rate),
                        )
                        received_ns = time.perf_counter_ns()
                        unread_samples = (int(read_task.in_stream.avail_samp_per_chan)
                                          if self.config.measure_ai_backlog else None)
                        batch = InputBatch(sample_index, buffer.copy(),
                                           (received_ns - started) / 1e6, received_ns, unread_samples)
                        sample_index += self.config.chunk_size
                        input_queue.put(batch, timeout=0.1)
                except Exception as exc:
                    if not reader_stop.is_set():
                        reader_errors.append(exc)
                        self.state.fault(f"AI reader failure: {type(exc).__name__}: {exc}")

            session_first_index = self.core.sample_index
            reader_thread = threading.Thread(target=ai_reader, name="ai-reader", daemon=True)
            reader_thread.start()
            LOG.info("AO idle at startup; finite pulses only when armed")

            try:
                while self.state.snapshot().running:
                    snapshot = self.state.snapshot()
                    if not snapshot.acquiring:
                        return
                    if snapshot.hardware_revision != session_hardware_revision:
                        LOG.info("Hardware routing changed; rebuilding NI AI/AO tasks")
                        return
                    try:
                        batch = input_queue.get(timeout=0.1)
                    except queue.Empty:
                        if reader_errors:
                            raise RuntimeError(f"AI reader failure: {reader_errors[0]}") from reader_errors[0]
                        continue
                    if not self.state.snapshot().acquiring:
                        return
                    block_started = time.perf_counter_ns()
                    _, safe, esn_ms, _ = self.core.process(
                        batch.values,
                        sample_index=batch.sample_index,
                        ao_target_sample_index=batch.sample_index,
                        finite_ao=True,
                        submit_pulse=lambda plan: scheduler.submit(
                            plan, received_ns=batch.received_ns, processing_started_ns=block_started,
                            unread_samples=batch.unread_samples),
                    )
                    if self.state.snapshot().mode != "closed-loop":
                        safe = np.zeros_like(safe)
                    self.last_command = safe
                    block_ms = (time.perf_counter_ns() - block_started) / 1e6
                    self.telemetry.update_block(
                        sample_index=self.core.sample_index, ai_ms=batch.read_ms, esn_ms=esn_ms, ao_ms=0.0,
                        block_ms=block_ms, deadline_ms=1_000 * self.config.chunk_size / self.config.sample_rate,
                        logger_backlog=self.core.recorder.backlog,
                    )
                    if self.core.recorder.error:
                        raise RuntimeError(self.core.recorder.error)
            finally:
                reader_stop.set()
                with contextlib.suppress(Exception):
                    read_task.stop()
                reader_thread.join(3.0)
                scheduler.stop()
                self.scheduler = None
                self.request_safe_zero()
                self.core.drain_ao_notifications()
                snapshot = self.state.snapshot()
                if not snapshot.acquiring and snapshot.fault is None:
                    self.state.acknowledge_drain(snapshot.generation)

    def request_safe_zero(self) -> None:
        super().request_safe_zero()
        if self.scheduler is not None:
            self.scheduler.request_safe_zero()


def load_mock_replay(path: Path, electrode_labels: tuple[str, str], sample_rate: int):
    """Compatibility wrapper for the typed finite replay loader."""
    replay = load_replay(path)
    if replay.sample_rate_hz != sample_rate:
        raise ValueError(f"mock replay rate {replay.sample_rate_hz:g} Hz does not match configured {sample_rate} Hz")
    return dataclasses.replace(replay, channel_labels=electrode_labels,
                               channel_roles=("input_1", "input_2"), analysis_channel_index=0)


class MockDaq(BaseDaq):
    def __init__(self, *args: Any, overload_ms: float = 0.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.overload_ms = overload_ms
        self.replay_index = 0
        self.mock_sample_index = 0
        self.scheduler = SimulatedAoScheduler(
            self.config, self.state, self.core.recorder, self.core.commit_actuator_event,
            self.core.record_ao_outcome, pulse_outcome=self.core.enqueue_ao_outcome,
        )
        self.core.set_local_account_sink(self.scheduler.enqueue_local_account)
        if self.config.mock_replay is None:
            raise ValueError("mock mode requires a replay recording")
        self.replay = (self.config.mock_replay_data if self.config.mock_replay_data is not None else
            load_mock_replay(self.config.mock_replay, self.config.electrode_labels, self.config.sample_rate))

    def run(self) -> None:
        LOG.info("Mock replay acquisition started: %s", self.config.mock_replay)
        period_s = self.config.chunk_size / self.config.sample_rate
        next_deadline = time.perf_counter()
        try:
            while self.state.snapshot().running:
                snapshot = self.state.snapshot()
                if not snapshot.acquiring:
                    time.sleep(min(0.05, period_s))
                    next_deadline = time.perf_counter()
                    continue
                next_deadline += period_s
                source_index = self.mock_sample_index
                block_started = time.perf_counter_ns()
                electrode_mv, raw_v, valid_count = self._next_input()
                if self.overload_ms:
                    time.sleep(self.overload_ms / 1_000)
                _, safe, esn_ms, _ = self.core.process(
                    electrode_mv, sample_index=source_index,
                    ao_target_sample_index=source_index + self.config.ao_lead_samples,
                    input_is_electrode_mV=True, raw_ai_V=raw_v,
                    input_roles=("input_1", "input_2"),
                    input_labels=snapshot.electrode_labels, input_analysis_channel_index=snapshot.analysis_channel_index,
                )
                if self.state.snapshot().mode != "closed-loop":
                    safe = np.zeros_like(safe)
                target_block = source_index // self.config.chunk_size + self.config.ao_lead_chunks
                command_generation = self.core.last_processed_generation
                if not self.scheduler.submit(target_block, safe, command_generation,
                                             self.core.last_pulse_events,
                                             self.core.last_admitted_pulse_plans):
                    self.core.record_ao_outcome(command_generation, False,
                                                "late or stale simulated command rejected")
                generated = self.scheduler.advance()
                self.last_command = generated.waveform_v.reshape(1, -1)
                block_ms = (time.perf_counter_ns() - block_started) / 1e6
                self.mock_sample_index = source_index + valid_count
                self.telemetry.update_block(
                    sample_index=self.mock_sample_index, ai_ms=0.0, esn_ms=esn_ms, ao_ms=0.0,
                    block_ms=block_ms, deadline_ms=period_s * 1_000,
                    logger_backlog=self.core.recorder.backlog,
                )
                remaining = next_deadline - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    next_deadline = time.perf_counter()
        finally:
            self.request_safe_zero()

    def _next_input(self) -> np.ndarray:
        indices = (np.arange(self.config.chunk_size) + self.replay_index) % self.replay.sample_count
        self.replay_index = int((self.replay_index + self.config.chunk_size) % self.replay.sample_count)
        mv = np.asarray(self.replay.electrode_mV[:, indices], dtype=np.float64).copy()
        raw = np.full_like(mv, np.nan)
        if self.replay.raw_V is not None:
            raw = np.asarray(self.replay.raw_V[:, indices], dtype=np.float64).copy()
        return mv, raw, self.config.chunk_size


class Watchdog:
    def __init__(self, config: AppConfig, state: RuntimeState, telemetry: Telemetry, daq: BaseDaq) -> None:
        self.config = config
        self.state = state
        self.telemetry = telemetry
        self.daq = daq
        self.thread = threading.Thread(target=self._run, name="watchdog", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        while self.state.snapshot().running:
            time.sleep(min(0.05, self.config.watchdog_timeout_s / 4))
            snapshot = self.state.snapshot()
            if not snapshot.acquiring or snapshot.mode != "closed-loop":
                continue
            age_s = (time.perf_counter_ns() - self.telemetry.snapshot()["last_heartbeat_ns"]) / 1e9
            if age_s > self.config.watchdog_timeout_s:
                self.daq.request_safe_zero()
                self.state.fault(f"DAQ watchdog expired after {age_s:.3f}s")
                LOG.critical("DAQ watchdog expired after %.3fs", age_s)


def serializable_config(config: AppConfig, *, clocked_ao: bool = True) -> dict[str, Any]:
    result = dataclasses.asdict(dataclasses.replace(config, mock_replay_data=None))
    result["chunk_size"] = config.chunk_size
    if clocked_ao:
        result["ao_lead_samples"] = config.ao_lead_samples
        result["ao_deadline_samples"] = config.ao_deadline_samples
    else:
        result.pop("ao_target_lead_ms")
    result["record_dir"] = str(config.record_dir)
    result["mock_replay"] = str(config.mock_replay) if config.mock_replay else None
    result.pop("mock_replay_data", None)
    result["model_artifact"] = str(config.model_artifact)
    result["hardware_profile"] = str(config.hardware_profile) if config.hardware_profile else None
    return result


async def websocket_handler(websocket: Any, state: RuntimeState, recorder: H5Recorder,
                            hub: UiHub, shutdown: asyncio.Event, config: AppConfig) -> None:
    client_queue = hub.subscribe()
    LOG.info("UI client connected")

    async def receive() -> None:
        async for message in websocket:
            response: dict[str, Any]
            try:
                command = json.loads(message)
                if not isinstance(command, dict) or not isinstance(command.get("command"), str):
                    raise ValueError("command must be a JSON object with a command string")
                name = command["command"]
                response_extra: dict[str, Any] = {}
                if name == "get_configuration":
                    response_extra.update({
                        "hardware": {
                            "selected_device": config.device,
                            "selected_ai": list(config.physical_ai_channels[:2]) if config.device else [],
                            "selected_ao": config.physical_ao_channel if config.device else "",
                            "amplifier_gain": list(config.amplifier_gain),
                            "devices": [item.as_dict() for item in config.hardware_inventory],
                        },
                        "controller_catalog": controller_catalog(),
                    })
                elif name == "start_recording":
                    recording_path = recorder.start(command.get("filename"))
                    state.set_recording(True)
                    response_extra["filename"] = recording_path.name
                elif name == "stop_recording":
                    state.set_recording(False)
                    await asyncio.to_thread(recorder.stop_recording)
                elif name == "start_acquisition":
                    if config.mock_replay is None and not config.device:
                        raise ValueError("select an acquisition device in Advanced Settings first")
                    state.set_acquiring(True)
                elif name == "stop_acquisition":
                    state.set_mode("control")
                    state.set_acquiring(False)
                elif name == "set_mode":
                    state.set_mode(str(command.get("mode", "")))
                elif name == "set_controller":
                    controller = str(command.get("controller", ""))
                    state.set_controller(controller)
                elif name == "set_controller_settings":
                    controller = state.snapshot().controller
                    supplied = command.get("settings")
                    if not isinstance(supplied, dict):
                        raise ValueError("settings must be a complete JSON object")
                    settings = complete_controller_settings(controller, supplied)
                    prepared = build_controller(controller, config.sample_rate, settings)
                    state.set_controller_settings(controller, settings, prepared)
                elif name == "set_stim":
                    stim_mode = str(command.get("stim_mode", state.snapshot().stim_mode))
                    gain = float(command.get("stim_gain", state.snapshot().stim_gain))
                    state.set_stim(stim_mode, gain)
                elif name == "set_output_settings":
                    state.set_output_settings(
                        amplitude_v=float(command.get("amplitude_v")),
                        duration_ms=float(command.get("duration_ms")),
                        polarity=str(command.get("polarity", "")),
                        refractory_s=float(command.get("refractory_s")),
                    )
                    if state.finite_output:
                        deadline = time.monotonic() + 2.0
                        while True:
                            output = state.snapshot()
                            if output.fault:
                                raise RuntimeError(output.fault)
                            if not output.acquiring:
                                response_extra["saved_for_start"] = True
                                break
                            if output.output_ready:
                                break
                            if time.monotonic() >= deadline:
                                raise RuntimeError("NI waveform has not finished loading")
                            await asyncio.sleep(0.01)
                elif name == "set_armed":
                    requested_ns = time.perf_counter_ns()
                    armed = bool(command.get("armed", False))
                    state.set_armed(armed)
                    LOG.info("AO arming command armed=%s requested_ns=%d applied_ns=%d",
                             armed, requested_ns, time.perf_counter_ns())
                elif name == "set_pulse_threshold":
                    state.set_pulse_threshold_std(float(command.get("pulse_threshold_std")))
                elif name == "set_pulse_window":
                    state.set_pulse_window_sec(float(command.get("pulse_window_sec")))
                elif name == "set_pulse_polarity":
                    state.set_pulse_polarity(str(command.get("pulse_polarity", "")))
                elif name == "set_channel_labels":
                    supplied = command.get("labels")
                    if not isinstance(supplied, list) or len(supplied) != 2:
                        raise ValueError("labels must contain exactly two channel names")
                    native = tuple(short_channel_name(channel)
                                   for channel in config.physical_ai_channels[:2])
                    labels = state.set_channel_labels(tuple(
                        str(supplied[index]).strip() or native[index] for index in range(2)
                    ))
                    recorder.set_electrode_labels(labels)
                elif name == "set_analysis_channel":
                    state.set_analysis_channel(int(command.get("index")))
                elif name == "set_hardware":
                    snapshot = state.snapshot()
                    if snapshot.recording:
                        raise ValueError("stop recording before changing hardware routing")
                    device_name = str(command.get("device", ""))
                    device = next((item for item in config.hardware_inventory
                                   if item.name == device_name), None)
                    if device is None:
                        raise ValueError("selected NI device is not available")
                    ai = tuple(str(value) for value in command.get("ai", ()))
                    ao = str(command.get("ao", ""))
                    if len(ai) != 2 or len(set(ai)) != 2:
                        raise ValueError("select two distinct input channels")
                    if any(value not in device.ai_channels for value in ai):
                        raise ValueError("selected input channel is not available on this device")
                    if ao not in device.ao_channels:
                        raise ValueError("selected output channel is not available on this device")
                    changed = (device.name != config.device or ai != tuple(config.ai_channels)
                               or ao != config.ao_channel)
                    if changed:
                        safe_generation = state.begin_hardware_change()
                        deadline = time.monotonic() + 2.0
                        while state.snapshot().transition_pending and time.monotonic() < deadline:
                            await asyncio.sleep(0.01)
                        if state.snapshot().transition_pending:
                            raise RuntimeError("timed out waiting for safe output drain before routing change")
                        object.__setattr__(config, "device", device.name)
                        object.__setattr__(config, "ai_channels", ai)
                        object.__setattr__(config, "ao_channel", ao)
                        labels = tuple(short_channel_name(value) for value in ai)
                        state.set_channel_labels(labels)
                        recorder.set_hardware_mapping(
                            device=device.name, ai_channels=ai, ao_channel=ao,
                            amplifier_gain=config.amplifier_gain, labels=labels)
                        state.commit_hardware_routing_change(safe_generation)
                    response_extra["changed"] = changed
                elif name == "set_amplifier_gain":
                    if state.snapshot().recording:
                        raise ValueError("stop recording before changing amplifier gains")
                    gains_raw = command.get("amplifier_gain")
                    if not isinstance(gains_raw, list) or len(gains_raw) != 2:
                        raise ValueError("amplifier_gain must contain exactly two values")
                    gains = tuple(float(value) for value in gains_raw)
                    if not all(math.isfinite(value) and value > 0 for value in gains):
                        raise ValueError("amplifier gains must be finite and greater than zero")
                    changed = gains != tuple(config.amplifier_gain)
                    if changed:
                        state.input_scaling_changed()
                        deadline = time.monotonic() + 2.0
                        while state.snapshot().transition_pending and time.monotonic() < deadline:
                            await asyncio.sleep(0.01)
                        if state.snapshot().transition_pending:
                            raise RuntimeError("timed out waiting for safe output drain before gain change")
                        object.__setattr__(config, "amplifier_gain", gains)
                        recorder.set_amplifier_gain(gains)
                    response_extra["changed"] = changed
                elif name == "clear_fault":
                    raise ValueError("faults are latched; safely restart the application after correcting the cause")
                elif name == "shutdown":
                    # Enter the safe state before asking main() to tear down the
                    # DAQ tasks, drain final AO notifications, and close the recorder.
                    state.set_mode("control")
                    state.set_acquiring(False)
                    state.set_recording(False)
                    shutdown.set()
                else:
                    raise ValueError(f"unknown command: {name}")
                response = {"type": "command_result", "command": name, "ok": True,
                            **state_message(state.snapshot()), **response_extra}
            except Exception as exc:
                response = {"type": "command_result", "command": locals().get("name", "unknown"),
                            "ok": False, "error": str(exc), **state_message(state.snapshot())}
                LOG.warning("Rejected UI command: %s", exc)
            await websocket.send(json.dumps(json_safe(response), allow_nan=False))

    async def transmit() -> None:
        while state.snapshot().running:
            packet = await client_queue.get()
            await websocket.send(packet)

    try:
        receiver = asyncio.create_task(receive())
        transmitter = asyncio.create_task(transmit())
        done, pending = await asyncio.wait({receiver, transmitter}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            with contextlib.suppress(ConnectionClosed):
                task.result()
    finally:
        hub.unsubscribe(client_queue)
        LOG.info("UI client disconnected")


def build_parser() -> argparse.ArgumentParser:
    return build_cli_parser(
        defaults=APP_DEFAULTS,
        controller_choices=controller_ids(),
    )


def load_hardware_profile(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    profile = json.loads(resolved.read_text(encoding="utf-8"))
    if profile.get("format_tag") != "echo-chamber-hardware-profile-v1":
        raise ValueError("unsupported hardware profile format")
    validation_status = profile.get("validation_status")
    if profile.get("validated_for_real_hardware") is not True:
        if validation_status != "confirmed_pending_test":
            raise ValueError(
                "hardware profile must be validated or explicitly marked confirmed_pending_test"
            )
        LOG.warning(
            "HARDWARE PROFILE CONFIRMED PENDING TEST: calibration and stimulation limits "
            "have not yet been verified on the NI rig (%s)", resolved,
        )
    required = {
        "amplifier_gain",
        "ao_command_gain_v_per_esn_unit",
        "safety",
    }
    missing = sorted(required - set(profile))
    if missing:
        raise ValueError(f"hardware profile is missing fields: {missing}")
    safety_required = {
        "max_command_v",
        "max_slew_v_per_s",
        "max_abs_area_v_s",
        "area_window_s",
        "max_active_fraction",
        "active_threshold_v",
        "max_consecutive_active_s",
    }
    safety = profile.get("safety")
    if not isinstance(safety, dict):
        raise ValueError("hardware profile safety must be an object")
    missing_safety = sorted(safety_required - set(safety))
    if missing_safety:
        raise ValueError(f"hardware profile safety is missing fields: {missing_safety}")
    gains = profile.get("amplifier_gain")
    if not isinstance(gains, list) or len(gains) != 2:
        raise ValueError("hardware profile amplifier_gain must contain exactly two values")
    numeric_values = {
        "amplifier_gain[0]": gains[0],
        "amplifier_gain[1]": gains[1],
        "ao_command_gain_v_per_esn_unit": profile.get("ao_command_gain_v_per_esn_unit"),
        **{f"safety.{name}": safety[name] for name in safety_required},
    }
    for name, value in numeric_values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"hardware profile {name} must be a finite number")
    return profile


def config_from_args(args: argparse.Namespace) -> AppConfig:
    mock_replay = args.mock_replay.resolve() if args.mock_replay else (DEFAULT_MOCK_REPLAY if args.mock else None)
    if args.bench_ao_edge:
        line, terminal = args.bench_ao_edge
        if (mock_replay is not None or not re.fullmatch(r"port0/line(?:[0-9]|[12][0-9]|3[01])", line)
                or not re.fullmatch(r"PFI(?:[0-9]|1[0-5])", terminal)):
            raise ValueError("--bench-ao-edge requires real NI and a port0/lineN PFIN pair")
    selected_device = None
    discovered_devices = ()
    if mock_replay is None:
        if not HAS_NIDAQMX:
            raise RuntimeError("nidaqmx and the native NI-DAQmx driver are required")
        try:
            discovered_devices = discover_ni_devices(nidaqmx)
        except Exception as exc:
            # Importing nidaqmx can succeed on a machine where the native driver
            # is unavailable (notably macOS). Keep configuration inspectable;
            # acquisition remains paused and cannot start without a device.
            LOG.warning("NI device discovery unavailable: %s: %s", type(exc).__name__, exc)
            discovered_devices = ()
        if args.device or len(discovered_devices) == 1:
            selected_device = (choose_ni_device(discovered_devices, args.device)
                               if discovered_devices else None)
    profile_path = (
        args.hardware_profile.resolve()
        if args.hardware_profile
        else (DEFAULT_HARDWARE_PROFILE if mock_replay is None else None)
    )
    profile = load_hardware_profile(profile_path) if profile_path else {}
    if mock_replay is None and not profile:
        raise ValueError("real NI hardware requires a calibration/safety profile")
    if mock_replay is None and args.dry_test_allow_sustained_ao:
        LOG.warning(
            "REAL-HARDWARE DRY TEST OVERRIDE ENABLED: charge, duty-cycle, and continuous-output "
            "limits are bypassed; connect only a scope or dummy load"
        )
    if mock_replay is None and any(
        value is not None
        for value in (
            args.amplifier_gain,
            args.ao_command_gain,
            args.max_command_v,
            args.max_slew_v_per_s,
        )
    ):
        LOG.warning(
            "REAL-HARDWARE CALIBRATION/SAFETY OVERRIDE CONFIRMED PENDING TEST: "
            "command-line values replace the profile for this run"
        )
    profile_safety = dict(profile.get("safety", {}))
    amplifier_gain = tuple(
        args.amplifier_gain or profile.get(
            "amplifier_gain", _ACQUISITION_DEFAULTS["amplifier_gain"])
    )
    ao_command_gain = float(
        args.ao_command_gain
        if args.ao_command_gain is not None
        else profile.get("ao_command_gain_v_per_esn_unit",
                         _ACQUISITION_DEFAULTS["ao_command_gain_v_per_esn_unit"])
    )
    electrode_labels = tuple(short_channel_name(channel) for channel in args.ai)
    analysis_channel_index = _ACQUISITION_DEFAULTS["analysis_channel_index"]
    replay_data = load_replay(mock_replay) if mock_replay is not None else None
    controller_settings = {
        definition.controller_id: controller_settings_for(definition.controller_id)
        for definition in controller_definitions()
        if definition.constructor == "sample_rate"
    }
    if args.controller_config:
        loaded_settings = json.loads(args.controller_config.resolve().read_text(encoding="utf-8"))
        if not isinstance(loaded_settings, dict):
            raise ValueError("controller config file must contain a JSON object")
        if controller_definition(args.controller).constructor != "sample_rate":
            raise ValueError("--controller-config applies only to sample-rate controllers")
        controller_settings[args.controller] = controller_settings_for(args.controller, loaded_settings)
        build_controller(args.controller, args.sample_rate, controller_settings[args.controller])
    return AppConfig(
        device=(selected_device.name if selected_device is not None else
                ("mock" if mock_replay else (args.device or ""))),
        ai_channels=tuple(args.ai),
        ao_channel=args.ao,
        hardware_inventory=discovered_devices,
        electrode_labels=electrode_labels,
        source_channel_regions=None,
        analysis_channel_index=analysis_channel_index,
        amplifier_gain=amplifier_gain,
        ao_command_gain_v_per_esn_unit=ao_command_gain,
        sample_rate=args.sample_rate,
        processing_block_ms=args.processing_block_ms,
        measure_ai_backlog=args.measure_ai_backlog,
        bench_ao_edge=tuple(args.bench_ao_edge) if args.bench_ao_edge else None,
        ao_target_lead_ms=args.ao_target_lead_ms,
        passthrough_dc_block_hz=args.passthrough_dc_block_hz,
        pulse_threshold_std=args.pulse_threshold_std,
        pulse_window_sec=args.pulse_window_sec,
        pulse_polarity=args.pulse_polarity,
        trigger_duration_ms=args.trigger_duration_ms,
        trigger_polarity=args.trigger_polarity,
        trigger_refractory_s=args.trigger_refractory_s,
        esn_backend=args.esn_backend,
        model_artifact=args.model_artifact.resolve(),
        controller=args.controller,
        controller_config=args.controller_config.resolve() if args.controller_config else None,
        controller_settings=controller_settings,
        hardware_profile=profile_path,
        terminal_config=args.terminal_config,
        record_dir=args.record_dir.resolve(),
        ws_host=args.host,
        ws_port=args.port,
        mock_replay=mock_replay,
        mock_replay_data=replay_data,
        actual_stim_monitor_channel=args.stim_monitor_ai,
        # Real hardware waits for an explicit Play action so the detected board
        # and channel mapping can be reviewed in Advanced Settings first.
        start_paused=(args.start_paused or mock_replay is None),
        open_browser=not args.no_browser,
        safety=SafetyConfig(
            max_command_v=float(
                args.max_command_v if args.max_command_v is not None
                else profile_safety.get("max_command_v", _SAFETY_DEFAULTS["max_command_v"])
            ),
            max_slew_v_per_s=float(
                args.max_slew_v_per_s if args.max_slew_v_per_s is not None
                else profile_safety.get("max_slew_v_per_s", _SAFETY_DEFAULTS["max_slew_v_per_s"])
            ),
            max_abs_area_v_s=float(profile_safety.get(
                "max_abs_area_v_s", _SAFETY_DEFAULTS["max_abs_area_v_s"])),
            area_window_s=float(profile_safety.get(
                "area_window_s", _SAFETY_DEFAULTS["area_window_s"])),
            max_active_fraction=float(profile_safety.get(
                "max_active_fraction", _SAFETY_DEFAULTS["max_active_fraction"])),
            active_threshold_v=float(profile_safety.get(
                "active_threshold_v", _SAFETY_DEFAULTS["active_threshold_v"])),
            max_consecutive_active_s=float(profile_safety.get(
                "max_consecutive_active_s", _SAFETY_DEFAULTS["max_consecutive_active_s"])),
            isolator_command_v_per_output_unit=profile_safety.get("isolator_command_v_per_output_unit"),
            allow_sustained_output_for_dry_test=args.dry_test_allow_sustained_ao,
        ),
    )


async def main() -> int:
    args = build_parser().parse_args()
    log_dir = args.record_dir.resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = log_dir / f"{stamp}_{os.getpid()}_run.log"
    handler = logging.FileHandler(log_path, mode="x", encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    try:
        LOG.info("Run diagnostics: %s", log_path)
        return await run_application(args, log_path)
    except Exception:
        LOG.exception("Echo Chamber failed")
        return 1
    finally:
        root_logger.removeHandler(handler)
        handler.close()


async def run_application(args: argparse.Namespace, log_path: Path) -> int:
    config = config_from_args(args)
    replay_mode = config.mock_replay is not None
    config.validate(clocked_ao=replay_mode)
    effective_config = serializable_config(config, clocked_ao=replay_mode)
    LOG.info("Configuration: %s", json.dumps(effective_config, default=str))
    if config.safety.allow_sustained_output_for_dry_test:
        LOG.warning(
            "DRY TEST MODE: sustained AO is allowed; use only with a scope or dummy load. "
            "Amplitude and slew limits remain active."
        )

    esn = EsnRuntime(config.model_artifact, config)
    if not replay_mode and esn.ready and not esn.production_eligible:
        LOG.warning(
            "MODEL VALIDATION PENDING: the selected ESN artifact is not marked "
            "production-eligible; hardware testing is continuing by explicit research choice"
        )
    state = RuntimeState(
        esn_ready=esn.ready,
        start_paused=config.start_paused,
        electrode_labels=config.electrode_labels,
        analysis_channel_index=config.analysis_channel_index,
        pulse_threshold_std=config.pulse_threshold_std,
        pulse_window_sec=config.pulse_window_sec,
        pulse_polarity=config.pulse_polarity,
        controller=config.controller,
        controller_ready={
            item.controller_id: (esn.ready if item.constructor == "esn_bridge" else True)
            for item in controller_definitions()
        },
        controller_settings=config.controller_settings,
        pulse_max_amplitude_v=config.safety.max_command_v,
        input_mapping_locked=False,
        trigger_duration_ms=config.trigger_duration_ms,
        trigger_polarity=config.trigger_polarity,
        trigger_refractory_s=config.trigger_refractory_s,
        finite_output=not replay_mode,
    )
    telemetry = Telemetry()
    hub = UiHub(config.ui_queue_packets)
    initial = state.snapshot()
    hub.publish(json.dumps(json_safe({
        "ai": [[], []], "ao": [[]], "trigger_preview": [[]],
        "pulse_threshold_preview": [[]], "sample_indices": [],
        "mode": initial.mode, "is_recording": initial.recording,
        "controller": initial.controller, "controller_ready": initial.controller_ready,
                    "controller_calibrated": initial.controller_calibrated,
        "transition_pending": initial.transition_pending,
                    "controller_settings": dict(initial.controller_settings),
        "config_generation": initial.generation, "controller_diagnostics": {},
        "input_mapping_locked": initial.input_mapping_locked,
        "is_acquiring": initial.acquiring, "stim_mode": initial.stim_mode,
        "stim_gain": initial.stim_gain,
        "pulse_amplitude_V": (initial.stim_gain if initial.controller != "none" else None),
        "max_pulse_amplitude_V": config.safety.max_command_v,
        "pulse_threshold_std": initial.pulse_threshold_std,
        "pulse_window_sec": initial.pulse_window_sec,
        "pulse_polarity": initial.pulse_polarity, "armed": initial.armed,
        "trigger_duration_ms": initial.trigger_duration_ms,
        "trigger_polarity": initial.trigger_polarity,
        "trigger_refractory_s": initial.trigger_refractory_s,
        "output_ready": initial.output_ready,
        "fault": initial.fault, "esn_ready": initial.esn_ready,
        "channels": list(initial.electrode_labels), "analysis_channel": initial.analysis_channel_index,
        "fs": config.sample_rate / config.visual_downsample,
        "sample_rate_hz": config.sample_rate, "ai_unit": "mV", "ao_unit": "V",
        "amplifier_gain": list(config.amplifier_gain),
        "ao_command_gain_v_per_esn_unit": config.ao_command_gain_v_per_esn_unit,
        "input_source_kind": ("replay_electrode_mV" if config.mock_replay is not None
                              else "ni_ai_raw_V"),
        "hardware": {
            "selected_device": config.device,
            "selected_ai": list(config.physical_ai_channels[:2]) if config.device else [],
            "selected_ao": config.physical_ao_channel if config.device else "",
            "amplifier_gain": list(config.amplifier_gain),
            "devices": [item.as_dict() for item in config.hardware_inventory],
        },
        "controller_catalog": controller_catalog(),
    }), allow_nan=False))
    metadata = {
        "application": "echoChamber.py",
        "run_log": log_path.name,
        "configuration": effective_config,
        "esn_artifact": str(config.model_artifact),
        "esn_ready": esn.ready,
        "controller": config.controller,
        "controller_config": str(config.controller_config) if config.controller_config else None,
        "esn_error": esn.error,
        "esn_bridge": "application-owned chunk adaptation and stimulation mapping",
        "ao_scheduler": "simulated-clocked" if replay_mode else "finite-on-demand",
        "ao_reuse_finite_task": not replay_mode,
        "ao_launch_method": "digital-edge" if config.bench_ao_edge else "software-start",
        "pulse_amplitude_unit": "AO V stimulus-isolator trigger level",
    }
    recorder = H5Recorder(config, metadata)
    loop = asyncio.get_running_loop()
    shutdown = asyncio.Event()
    # Bind the UI endpoint before starting any DAQ or AO thread. A port error
    # therefore cannot leave hardware acquisition running without controls.
    server = await websockets.serve(
        lambda websocket: websocket_handler(websocket, state, recorder, hub, shutdown, config),
        config.ws_host,
        config.ws_port,
    )
    LOG.info("UI server listening at ws://%s:%d", config.ws_host, config.ws_port)

    core = AsyncUiProcessingCore(config, state, esn, recorder, hub, loop, telemetry)
    daq: BaseDaq = (
        MockDaq(config, state, core, telemetry, overload_ms=args.mock_overload_ms)
        if replay_mode else RealDaq(config, state, core, telemetry)
    )
    watchdog = Watchdog(config, state, telemetry, daq)

    def daq_worker() -> None:
        try:
            daq.run()
        except Exception as exc:
            message = f"DAQ failure: {type(exc).__name__}: {exc}"
            LOG.error("%s\n%s", message, traceback.format_exc())
            daq.request_safe_zero()
            state.fault(message)
        finally:
            # The AO owner has stopped before the core flushes its final typed
            # notifications. This stays on the DAQ/core owner thread and does
            # not synthesize a source block or advance safety/controller time.
            try:
                core.drain_ao_notifications()
            except Exception as exc:
                message = f"AO notification drain failure: {type(exc).__name__}: {exc}"
                LOG.error("%s\n%s", message, traceback.format_exc())
                state.fault(message)

    daq_thread = threading.Thread(target=daq_worker, name="daq", daemon=True)
    daq_thread.start()
    watchdog.start()

    if config.open_browser:
        ui_path = BASE_DIR / "index.html"
        # A versioned file URL prevents browsers from reusing an older inline
        # script after the GUI changes while keeping the WebSocket endpoint explicit.
        ui_url = f"{ui_path.as_uri()}?v={ui_path.stat().st_mtime_ns}&wsPort={config.ws_port}"
        webbrowser.open(ui_url)

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, shutdown.set)
    timer: Optional[asyncio.Task[None]] = None
    if args.run_seconds is not None:
        async def stop_later() -> None:
            await asyncio.sleep(max(0.0, args.run_seconds))
            shutdown.set()
        timer = asyncio.create_task(stop_later())

    try:
        while not shutdown.is_set():
            await asyncio.sleep(0.2)
            snapshot = state.snapshot()
            if snapshot.fault and not daq_thread.is_alive():
                LOG.error("DAQ stopped in fault state: %s", snapshot.fault)
                shutdown.set()
    finally:
        state.set_recording(False)
        state.stop()
        daq.request_safe_zero()
        await asyncio.to_thread(daq_thread.join, 8.0)
        if daq_thread.is_alive():
            message = "DAQ worker did not stop within 8 seconds; waiting before recorder close"
            LOG.critical(message)
            state.fault(message)
            daq.request_safe_zero()
            # Do not close H5 or flush Core concurrently with a live DAQ owner.
            await asyncio.to_thread(daq_thread.join)
        await asyncio.to_thread(recorder.close)
        core.close_ui()
        server.close()
        await server.wait_closed()
        if timer:
            timer.cancel()
        LOG.info("Shutdown complete; telemetry=%s", telemetry.snapshot())
    return 1 if state.snapshot().fault else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    try:
        raise SystemExit(asyncio.run(main()))
    except KeyboardInterrupt:
        raise SystemExit(130)
