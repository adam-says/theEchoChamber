from __future__ import annotations

from types import SimpleNamespace
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import re
import shutil
from collections import deque
from unittest import mock

import numpy as np
import pytest
from controllers import ControllerAction, PulseActuator

import echoChamber as app


def make_state(controller: str = "rule") -> app.RuntimeState:
    return app.RuntimeState(
        esn_ready=False, start_paused=False, electrode_labels=("CA3", "EC"), analysis_channel_index=1,
        pulse_threshold_std=3.0, pulse_window_sec=10.0, controller=controller,
        controller_ready={"esn": False, "rule": True, "pid": True},
    )


def test_hardware_change_forces_open_loop_and_can_rebuild_after_drain():
    state = make_state()
    state.set_mode("closed-loop")
    state.update_controller_calibration("rule", True)

    generation = state.begin_hardware_change()
    changing = state.snapshot()
    assert changing.mode == "control"
    assert not changing.armed
    assert changing.transition_pending
    assert not changing.controller_calibrated

    state.acknowledge_drain(generation)
    state.commit_hardware_routing_change(generation)
    changed = state.snapshot()
    assert changed.hardware_revision == 1
    assert not changed.transition_pending


def test_hardware_change_is_blocked_only_while_recording():
    state = make_state()
    state.set_acquiring(False)
    generation = state.begin_hardware_change()
    assert not state.snapshot().transition_pending
    state.commit_hardware_routing_change(generation)

    state.set_recording(True)
    with pytest.raises(ValueError, match="stop recording"):
        state.begin_hardware_change()


def make_config() -> app.AppConfig:
    return app.AppConfig(processing_block_ms=5.0)


def test_actuator_exposes_phase_high_water_and_real_reset_count_without_changing_mapping():
    actuator = PulseActuator()
    actuator.arm()
    valid = np.ones(100, dtype=bool)
    first = actuator.process(
        ControllerAction(kind="pulse_rate", requested_rate_hz=1.0),
        first_sample_index=0, sample_count=100, sample_rate_hz=1_000.0,
        armed=True, validity_mask=valid, amplitude_v=0.5, generation=1,
    )
    # With no earlier pulse, a new burst fires on its first sample.
    assert first.rendered_count == 1
    assert [plan.source_onset_sample_index for plan in first.pulse_plans] == [0]
    assert actuator.rate_phase == pytest.approx(0.0995)
    assert actuator.rate_phase_high_water == pytest.approx(1.0995)
    assert actuator.rate_phase_reset_count == 0

    actuator.process(
        ControllerAction(kind="none"), first_sample_index=100, sample_count=100,
        sample_rate_hz=1_000.0, armed=True, validity_mask=valid,
        amplitude_v=0.5, generation=1,
    )
    assert actuator.rate_phase == 0.0
    assert actuator.rate_phase_reset_count == 1
    assert actuator.rate_phase_high_water == pytest.approx(1.0995)


def test_flickering_rate_request_starts_bursts_without_exceeding_the_rate():
    """PID output that drops to zero between updates must still produce pulses, never closer than 1/rate."""
    actuator = PulseActuator(refractory_s=0.0)
    actuator.arm()
    fs, block, rate = 20_000.0, 100, 2.0
    onsets = []
    for index in range(400):  # 2 s of 5 ms blocks, rate on every other block
        result = actuator.process(
            ControllerAction(kind="pulse_rate", requested_rate_hz=rate if index % 2 == 0 else 0.0),
            first_sample_index=index * block, sample_count=block, sample_rate_hz=fs,
            armed=True, validity_mask=np.ones(block, dtype=bool), amplitude_v=0.5, generation=1,
            enforce_sample_interval=False,
        )
        onsets += [plan.source_onset_sample_index for plan in result.pulse_plans]
    assert onsets[0] == 0
    assert len(onsets) >= 3
    assert min(np.diff(onsets)) >= fs / rate


def test_ui_diagnostics_serialize_as_strict_json_during_calibration():
    import json

    value = app.json_safe({
        "z_score": float("nan"), "rate": np.float64(np.inf), "x": 1.5,
        "f32": np.array([1.25, np.nan, np.inf], dtype=np.float32),
        "f64": np.array([[2.5, -np.inf]], dtype=np.float64),
        "ints": np.array([1, 2], dtype=np.int64),
        "bools": np.array([True, False], dtype=np.bool_),
        "scalar_float": np.array(np.nan, dtype=np.float64),
        "scalar_int": np.array(7, dtype=np.int32),
        "objects": np.array([np.float32(3.0), {"nested": np.float64(np.nan)}], dtype=object),
    })
    assert value == {
        "z_score": None, "rate": None, "x": 1.5,
        "f32": [1.25, None, None], "f64": [[2.5, None]],
        "ints": [1, 2], "bools": [True, False],
        "scalar_float": None, "scalar_int": 7,
        "objects": [3.0, {"nested": None}],
    }
    packet = json.dumps(value, allow_nan=False)
    reject_nonstandard_constant = lambda token: (_ for _ in ()).throw(ValueError(token))
    assert json.loads(packet, parse_constant=reject_nonstandard_constant) == value
    with pytest.raises(ValueError, match="NaN"):
        json.loads('{"ai":[NaN]}', parse_constant=reject_nonstandard_constant)


def test_paused_ui_frame_arrays_remain_strict_json():
    import json

    frame = {
        "ai": np.full((2, 4), np.nan, dtype=np.float32),
        "ao": np.zeros((1, 4), dtype=np.float64),
        "passthrough_preview": np.full((1, 4), np.nan, dtype=np.float64),
        "pulse_threshold_preview": np.full((1, 4), np.nan, dtype=np.float64),
        "sample_indices": np.arange(4, dtype=np.uint64),
    }
    packet = json.dumps(app.json_safe(frame), allow_nan=False, separators=(",", ":"))
    reject_nonstandard_constant = lambda token: (_ for _ in ()).throw(ValueError(token))
    decoded = json.loads(packet, parse_constant=reject_nonstandard_constant)
    assert decoded["ai"] == [[None] * 4, [None] * 4]
    assert decoded["ao"] == [[0.0] * 4]
    assert decoded["passthrough_preview"] == [[None] * 4]
    assert decoded["pulse_threshold_preview"] == [[None] * 4]
    assert decoded["sample_indices"] == [0, 1, 2, 3]


def event(pulse_id: str, *, onset: int, count: int, generation: int = 0):
    return SimpleNamespace(
        pulse_id=pulse_id, requested_sample_index=onset, source_onset_sample_index=onset,
        target_onset_sample_index=onset, latest_sample_index=onset,
        status="rendered_for_ao", generation=generation, rendered_sample_count=count,
    )


def test_transition_block_cannot_relabel_previous_block_pulse_events():
    class Core(app.ProcessingCore):
        def _publish_ui(self, *args, **kwargs):
            pass

    config = app.dataclasses.replace(make_config(), controller="rule")
    state = make_state()
    core = Core(config, state, SimpleNamespace(ready=False, streamer=None, reset=lambda: None), object(), object(), None,
                app.Telemetry())
    core._last_pulse_events = (event("prior-generation", onset=2100, count=100),)
    state.set_mode("closed-loop")
    current_generation = state.snapshot().generation
    core.process(np.zeros((2, config.chunk_size)), sample_index=0, input_is_electrode_mV=True)
    assert core.last_processed_generation == current_generation
    assert core.last_pulse_events == ()
    assert core._input_source_kind == "electrode_mV"
    core.process(np.zeros((2, config.chunk_size)), sample_index=config.chunk_size,
                 input_is_electrode_mV=False)
    assert core._input_source_kind == "ni_ai_raw_V"


def _make_baseline_handoff_core(*, band_rule=(100.0, 250.0), band_pid=(100.0, 250.0)):
    class Core(app.ProcessingCore):
        def _publish_ui(self, *args, **kwargs):
            pass

    settings = {
        "rule": app.controller_settings_for("rule", {"band_hz": band_rule}),
        "pid": app.controller_settings_for("pid", {"band_hz": band_pid}),
    }
    config = app.dataclasses.replace(make_config(), controller="rule", controller_settings=settings)
    state = app.RuntimeState(
        esn_ready=False, start_paused=False, electrode_labels=("CA3", "EC"), analysis_channel_index=1,
        pulse_threshold_std=3.0, pulse_window_sec=10.0, controller="rule",
        controller_ready={"esn": False, "rule": True, "pid": True},
        controller_settings=settings,
    )
    esn = SimpleNamespace(ready=False, streamer=None, reset=lambda: None)
    core = Core(config, state, esn, object(), object(), None, app.Telemetry())
    return core, state


def _make_armed_discontinuity_core():
    class Core(app.ProcessingCore):
        def _publish_ui(self, *args, **kwargs):
            pass

    settings = {
        "rule": app.controller_settings_for("rule"),
        "pid": app.controller_settings_for("pid"),
    }
    config = app.dataclasses.replace(make_config(), controller="rule", controller_settings=settings)
    state = app.RuntimeState(
        trigger_duration_ms=5.0,  # long enough to continue into the next block
        esn_ready=False, start_paused=False, electrode_labels=("CA3", "EC"), analysis_channel_index=1,
        pulse_threshold_std=3.0, pulse_window_sec=10.0, controller="rule",
        controller_ready={"esn": False, "rule": True, "pid": True}, controller_settings=settings,
    )
    state.set_stim("threshold_pulse", 0.5)
    state.set_mode("closed-loop")
    state.acknowledge_drain(state.snapshot().generation)
    state.update_controller_calibration("rule", True)
    state.set_armed(True)
    core = Core(config, state, SimpleNamespace(ready=False, streamer=None, reset=lambda: None),
                object(), object(), None, app.Telemetry())
    return core, state


@pytest.mark.parametrize("discontinuity", ["gap", "masked_nan", "source_change"])
def test_acquired_discontinuity_disarms_coalesces_and_suppresses_controller(discontinuity):
    core, state = _make_armed_discontinuity_core()
    config = core.config
    block = np.zeros((2, config.chunk_size), dtype=np.float64)
    controller = core.controllers["rule"]
    original_step = controller.step
    steps = []

    def counted_step(inp):
        steps.append(inp.first_sample_index)
        return original_step(inp)

    controller.step = counted_step
    initial_generation = state.snapshot().generation
    core.process(block, sample_index=0, input_is_electrode_mV=True)
    assert state.snapshot().generation == initial_generation  # first source binding is not a change
    assert not state.snapshot().transition_pending
    assert len(steps) == 1
    controller.envelope.baseline = (0.25, 0.05)
    core.controllers["pid"].envelope.baseline = (0.5, 0.1)
    state.update_controller_calibration("rule", True)
    assert state.snapshot().armed
    core.actuator.arm()
    staged = core.actuator.process(
        ControllerAction(kind="pulse_events", pulse_sample_indices=(10,)),
        first_sample_index=0, sample_count=config.chunk_size,
        sample_rate_hz=config.sample_rate, armed=True,
        validity_mask=np.ones(config.chunk_size, dtype=bool), amplitude_v=0.5,
        generation=state.snapshot().generation, scheduler_lead_samples=0,
    )
    assert staged.pulse_events
    committed_pulse_id = staged.pulse_events[0].pulse_id
    core.actuator.commit(committed_pulse_id, 20)
    assert committed_pulse_id in core.actuator.committed_pulse_ids()

    if discontinuity == "gap":
        event_index = 3 * config.chunk_size
        event_block = block.copy()
        kwargs = {"input_is_electrode_mV": True}
    elif discontinuity == "masked_nan":
        event_index = config.chunk_size
        event_block = block.copy()
        event_block[0, 25] = np.nan
        kwargs = {"input_is_electrode_mV": True}
    else:
        event_index = config.chunk_size
        event_block = block.copy()
        kwargs = {
            "input_is_electrode_mV": True,
            "input_labels": ("Cortex", "CA3"),
            "input_roles": ("Cortex", "CA3"),
            "input_analysis_channel_index": 0,
        }

    before_generation = state.snapshot().generation
    core.process(event_block, sample_index=event_index, **kwargs)
    snapshot = state.snapshot()
    assert snapshot.generation == before_generation + 1
    assert snapshot.transition_pending
    assert not snapshot.armed
    assert not snapshot.controller_calibrated
    assert controller.envelope.baseline is None
    assert core.controllers["pid"].envelope.baseline is None
    assert len(steps) == 1  # current source-discontinuity block did not update the controller
    assert core.last_processed_generation == snapshot.generation
    assert committed_pulse_id in core.actuator.committed_pulse_ids()

    repeat_block = block.copy()
    repeat_index = event_index + config.chunk_size
    repeat_kwargs = kwargs
    if discontinuity == "masked_nan":
        repeat_block[0, 25] = np.nan
    core.process(repeat_block, sample_index=repeat_index, **repeat_kwargs)
    assert state.snapshot().generation == snapshot.generation
    assert state.snapshot().transition_pending
    assert not state.snapshot().armed
    assert len(steps) == 1


def test_source_gap_waits_for_drain_ack_then_requires_fresh_calibration_and_rearm():
    core, state = _make_armed_discontinuity_core()
    block = np.zeros((2, core.config.chunk_size), dtype=np.float64)
    controller = core.controllers["rule"]
    original_step = controller.step
    steps = []

    def counted_step(inp):
        steps.append(inp.first_sample_index)
        return original_step(inp)

    controller.step = counted_step
    core.process(block, sample_index=0, input_is_electrode_mV=True)
    controller.envelope.baseline = (0.25, 0.05)
    state.update_controller_calibration("rule", True)
    assert state.snapshot().armed

    core.process(block, sample_index=3 * core.config.chunk_size, input_is_electrode_mV=True)
    generation = state.snapshot().generation
    assert state.snapshot().transition_pending
    assert not state.snapshot().armed
    assert not state.snapshot().controller_calibrated
    assert len(steps) == 1

    assert state.snapshot().transition_pending  # the finite AO worker has not acknowledged the drain
    core.process(block, sample_index=4 * core.config.chunk_size, input_is_electrode_mV=True)
    assert state.snapshot().generation == generation
    assert len(steps) == 1  # no calibration/controller update before drain acknowledgement

    state.acknowledge_drain(generation)  # what the idle finite AO worker does
    assert not state.snapshot().transition_pending
    assert not state.snapshot().armed
    assert not state.snapshot().controller_calibrated

    core.process(block, sample_index=5 * core.config.chunk_size, input_is_electrode_mV=True)
    assert len(steps) == 2  # controller may begin fresh calibration only after the drain ack
    assert not state.snapshot().armed  # acknowledgement never rearms stimulation


def test_rule_to_pid_reuses_frozen_baseline_for_same_feature_and_starts_filter_guard():
    core, state = _make_baseline_handoff_core()
    block = np.zeros((2, core.config.chunk_size))
    core.process(block, sample_index=0, input_is_electrode_mV=True)
    baseline = (0.25, 0.05)
    core.controllers["rule"].envelope.baseline = baseline

    state.set_mode("closed-loop")
    state.acknowledge_drain(state.snapshot().generation)
    core.process(block, sample_index=core.config.chunk_size, input_is_electrode_mV=True)
    assert core.controllers["rule"].envelope.baseline == baseline

    state.set_controller("pid")
    state.acknowledge_drain(state.snapshot().generation)
    core.process(block, sample_index=2 * core.config.chunk_size, input_is_electrode_mV=True)
    pid_envelope = core.controllers["pid"].envelope
    assert pid_envelope.baseline == baseline
    assert pid_envelope.feature_recovery_remaining_samples == (
        pid_envelope.feature_recovery_samples - core.config.chunk_size
    )


def test_controller_switch_does_not_reuse_baseline_across_feature_bands():
    core, state = _make_baseline_handoff_core(band_pid=(150.0, 350.0))
    block = np.zeros((2, core.config.chunk_size))
    core.process(block, sample_index=0, input_is_electrode_mV=True)
    core.controllers["rule"].envelope.baseline = (0.25, 0.05)
    state.set_controller("pid")
    state.acknowledge_drain(state.snapshot().generation)
    core.process(block, sample_index=core.config.chunk_size, input_is_electrode_mV=True)
    assert core.controllers["pid"].envelope.baseline is None
    assert core.controllers["pid"].envelope.feature_recovery_remaining_samples == 0


def test_acquisition_gap_in_control_invalidates_all_cached_controller_baselines():
    core, state = _make_baseline_handoff_core()
    block = np.zeros((2, core.config.chunk_size))
    core.process(block, sample_index=0, input_is_electrode_mV=True)
    core.controllers["rule"].envelope.baseline = (0.25, 0.05)
    core.controllers["pid"].envelope.baseline = (0.5, 0.1)

    # The missing acquisition span arrives while in Control mode.
    core.process(block, sample_index=5 * core.config.chunk_size, input_is_electrode_mV=True)
    assert core.controllers["rule"].envelope.baseline is None
    assert core.controllers["pid"].envelope.baseline is None
    assert not state.snapshot().controller_calibrated

    state.set_controller("pid")
    state.acknowledge_drain(state.snapshot().generation)
    core.process(block, sample_index=6 * core.config.chunk_size, input_is_electrode_mV=True)
    assert core.controllers["pid"].envelope.baseline is None


def test_nonfinite_unmasked_input_in_control_invalidates_all_cached_baselines():
    core, state = _make_baseline_handoff_core()
    block = np.zeros((2, core.config.chunk_size))
    core.process(block, sample_index=0, input_is_electrode_mV=True)
    core.controllers["rule"].envelope.baseline = (0.25, 0.05)
    core.controllers["pid"].envelope.baseline = (0.5, 0.1)

    invalid = block.copy()
    invalid[0, 50] = np.nan
    core.process(invalid, sample_index=core.config.chunk_size, input_is_electrode_mV=True)
    assert core.controllers["rule"].envelope.baseline is None
    assert core.controllers["pid"].envelope.baseline is None
    assert not state.snapshot().controller_calibrated


def _make_display_publisher():
    config = app.dataclasses.replace(
        app.AppConfig(), sample_rate=3_000, processing_block_ms=100.0 / 3.0,
        visual_downsample=3, ui_interval_s=0.1,
    )
    core = object.__new__(app.AsyncUiProcessingCore)
    core.config = config
    core._ui_jobs = __import__("queue").Queue(maxsize=1)
    core._ui_stopping = threading.Event()
    core._display_step = 3
    core._display_capacity_points = 100
    core._display_ring = app.UiDisplayRing(100)
    core._display_sequence = 0
    core._display_overwritten_points = 0
    core._display_jobs_replaced = 0
    core._display_interpretation_generation = 0
    core._display_interpretation_signature = None
    core._ui_input_signature = ("CA3", "EC", "CA3", "Cortex", 1, "electrode_mV")
    core._last_diagnostics = {}
    core._controller_plot = None
    core._input_source_kind = "electrode_mV"
    core.sample_index = 1
    core.last_ui_ns = 0
    return core, make_state().snapshot()


def test_ui_ring_uses_absolute_decimation_and_never_repeats_samples():
    core, snapshot = _make_display_publisher()
    block = np.arange(100, dtype=np.float64).reshape(1, -1)
    core._publish_ui(np.vstack([block, block]), block, block, block, snapshot, None)
    first = core._ui_jobs.get_nowait()
    np.testing.assert_array_equal(first.sample_indices, np.arange(3, 100, 3, dtype=np.uint64))
    assert first.display_window_capacity_points == 100

    core.sample_index = 101
    core.last_ui_ns = -1_000_000_000
    core._publish_ui(np.vstack([block, block]), block, block, block, snapshot, None)
    second = core._ui_jobs.get_nowait()
    np.testing.assert_array_equal(second.sample_indices, np.arange(102, 199, 3, dtype=np.uint64))
    assert np.all(second.sample_indices % 3 == 0)
    assert not np.intersect1d(first.sample_indices, second.sample_indices).size


def test_ui_ring_bounds_overwrites_and_resets_on_interpretation_change():
    core, snapshot = _make_display_publisher()
    long_block = np.arange(1_000, dtype=np.float64).reshape(1, -1)
    core.sample_index = 1
    core._publish_ui(np.vstack([long_block, long_block]), long_block, long_block,
                     long_block, snapshot, None)
    first = core._ui_jobs.get_nowait()
    assert first.sample_indices.size == 100
    assert first.display_overwritten_points > 0
    assert np.all(first.sample_indices % 3 == 0)

    core.sample_index = 1_001
    core.last_ui_ns = -1_000_000_000
    core._publish_ui(np.vstack([long_block, long_block]), long_block, long_block,
                     long_block, snapshot, None)
    core._ui_input_signature = ("Cortex", "CA3", "Cortex", "CA3", 0, "electrode_mV")
    core.sample_index = 0
    core.last_ui_ns = -1_000_000_000
    short_block = long_block[:, :100]
    core._publish_ui(np.vstack([short_block, short_block]), short_block, short_block,
                     short_block, snapshot, None)
    changed = core._ui_jobs.get_nowait()
    assert changed.display_interpretation_generation == 1
    assert changed.display_jobs_replaced == 1
    assert changed.sample_indices.size == 34
    assert changed.sample_indices[0] == 0
    assert changed.sample_indices[-1] < 100


def test_ui_breaks_lines_at_source_index_gaps():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the browser gap helper")
    html = (Path(__file__).resolve().parents[1] / "index.html").read_text(encoding="utf-8")
    match = re.search(
        r"function displayGapTimestamp\([^)]*\)\s*\{[^}]*\}", html, re.DOTALL
    )
    assert match is not None
    script = (
        match.group(0)
        + "\nprocess.stdout.write(JSON.stringify(["
        + "displayGapTimestamp(100, 110, 1000, 10),"
        + "displayGapTimestamp(100, 200, 1000, 10)]));"
    )
    result = subprocess.run([node, "-e", script], check=True, capture_output=True, text=True)
    assert result.stdout == "[null,0.15]"

def test_mock_replay_cursor_does_not_skip_to_ao_sample_clock():
    config = make_config()
    mock_daq = object.__new__(app.MockDaq)
    mock_daq.config = config
    mock_daq.state = make_state()
    mock_daq.replay_index = 0
    mock_daq.mock_sample_index = 50_000  # independent AO clock is far ahead
    mock_daq.replay = SimpleNamespace(
        sample_count=2 * config.chunk_size,
        electrode_mV=np.vstack((np.arange(2 * config.chunk_size),
                                -np.arange(2 * config.chunk_size))).astype(np.float64),
        raw_V=None,
    )

    electrode_mv, raw_v, valid_count = mock_daq._next_input()
    assert valid_count == config.chunk_size
    assert mock_daq.replay_index == config.chunk_size
    np.testing.assert_array_equal(electrode_mv[:, :config.chunk_size], mock_daq.replay.electrode_mV[:, :config.chunk_size])
    assert np.all(np.isnan(raw_v))


def test_incremental_safety_history_matches_reference_and_resets_on_trip():
    config = app.SafetyConfig(
        max_command_v=1.0, max_slew_v_per_s=2_000.0, max_abs_area_v_s=0.004,
        area_window_s=0.02, max_active_fraction=0.15, active_threshold_v=0.5,
        max_consecutive_active_s=0.005,
    )
    optimized = app.StimulusSafetyAdapter(config, 20_000)
    area = deque(maxlen=400)
    active = deque(maxlen=400)
    previous = 0.0
    consecutive = 0
    rng = np.random.default_rng(142)
    blocks = [rng.normal(0.0, 0.3, 100) for _ in range(120)]
    blocks[20][:] = 0.9
    blocks[70][:] = -0.8

    for raw in blocks:
        signal = np.clip(raw, -config.max_command_v, config.max_command_v)
        reference = np.empty_like(signal)
        for index, value in enumerate(signal):
            delta = float(value) - previous
            previous += min(config.max_slew_v_per_s / 20_000,
                            max(-config.max_slew_v_per_s / 20_000, delta))
            reference[index] = previous
        for value in reference:
            area.append(float(value) / 20_000)
            flag = int(abs(float(value)) >= config.active_threshold_v)
            active.append(flag)
            consecutive = consecutive + 1 if flag else 0
        reason = None
        if abs(sum(area)) > config.max_abs_area_v_s:
            reason = "net command area limit exceeded"
        elif len(active) == active.maxlen and sum(active) / len(active) > config.max_active_fraction:
            reason = "stimulation duty-cycle limit exceeded"
        elif consecutive > int(config.max_consecutive_active_s * 20_000):
            reason = "continuous stimulation limit exceeded"
        if reason is not None:
            reference[:] = 0.0
            area.clear()
            active.clear()
            previous = 0.0
            consecutive = 0

        safe, optimized_reason = optimized.process(raw)
        assert optimized_reason == reason
        np.testing.assert_allclose(safe.reshape(-1), reference, rtol=0, atol=1e-14)
        assert len(optimized.area_history) == len(area)
        assert len(optimized.active_history) == len(active)
        assert optimized.consecutive_active == consecutive
        assert optimized.active_count == sum(active)
        np.testing.assert_allclose(optimized.area_sum_v_s, sum(area), rtol=0, atol=1e-14)


def test_full_pulse_safety_admission_does_not_advance_live_history():
    safety = app.StimulusSafetyAdapter(make_config().safety, 20_000)
    safety.process(np.zeros(100))
    before = (safety.previous_v, tuple(safety.area_history), tuple(safety.active_history),
              safety.area_sum_v_s, safety.active_count, safety.consecutive_active)
    safe_tail, reason = safety.admit_pulse_tail(np.full(100, 0.01))
    after = (safety.previous_v, tuple(safety.area_history), tuple(safety.active_history),
             safety.area_sum_v_s, safety.active_count, safety.consecutive_active)
    assert reason is None
    assert safe_tail.shape == (1, 100)
    assert before == after


def test_rejected_complete_pulse_plan_stages_neither_first_segment_nor_tail():
    from controllers import ControllerAction, ControllerDiagnostics, PulseEvent, PulsePlan, StepResult

    class Core(app.ProcessingCore):
        def _publish_ui(self, *args, **kwargs):
            pass

    class Controller:
        def reset(self, keep_calibration=False):
            pass

        def drain(self):
            pass

        def step(self, inp):
            return StepResult(
                ControllerAction(),
                ControllerDiagnostics("rule", True, True, 0.0, 0.0, 1.0, 0.0,
                                      3.0, 0.0, 0.0, "ready", inp.generation),
            )

    class EventTelemetry(app.Telemetry):
        def trip(self):
            pass

    config = app.AppConfig(
        processing_block_ms=5.0,
        safety=app.SafetyConfig(
            max_command_v=1.0, max_slew_v_per_s=20_000.0, max_abs_area_v_s=0.0002,
            area_window_s=1.0, max_active_fraction=1.0, active_threshold_v=0.1,
            max_consecutive_active_s=0.001,
        ),
    )
    state = make_state()
    state.set_stim("threshold_pulse", 0.5)
    state.set_mode("closed-loop")
    state.acknowledge_drain(state.snapshot().generation)
    state.update_controller_calibration("rule", True)
    state.set_armed(True)
    core = Core(config, state, app.EsnRuntime(None, config), object(), object(), None,
                EventTelemetry())
    core.controllers["rule"] = Controller()
    waveform = np.full(100, 0.5)
    source_onset = 0
    target_onset = source_onset
    event_value = PulseEvent("unsafe-plan", source_onset, source_onset, target_onset,
                             "rendered_for_ao", state.snapshot().generation, 20, 99)
    plan = PulsePlan("unsafe-plan", state.snapshot().generation, source_onset, target_onset, 99, waveform)

    def render_proposal(*args, **kwargs):
        current = np.zeros(config.chunk_size)
        current[:20] = waveform[:20]
        return SimpleNamespace(waveform_v=current, pulse_events=(event_value,), requested_rate_hz=1.0,
                               rendered_count=20, reason="rendered", pulse_plans=(plan,))

    core.actuator.process = render_proposal
    submitted = []
    _, safe, _, reason = core.process(np.zeros((2, config.chunk_size)), sample_index=0,
                                      input_is_electrode_mV=True, submit_pulse=submitted.append)
    assert reason is not None and "full pulse plan failed safety admission" in reason
    assert not np.any(safe)
    assert core.last_admitted_pulse_plans == ()
    assert core.last_pulse_events[0].status == "rejected_safety"
    assert core.last_pulse_events[0].rendered_sample_count == 0
    assert submitted == []


def test_uncalibrated_controller_can_compute_but_cannot_arm_until_after_drain():
    state = make_state("rule")
    state.set_stim("threshold_pulse", 0.5)
    state.set_mode("closed-loop")
    state.acknowledge_drain(state.snapshot().generation)
    with pytest.raises(ValueError, match="baseline calibration"):
        state.set_armed(True)
    state.update_controller_calibration("rule", True)
    state.set_armed(True)
    assert state.snapshot().armed

    # Armed output locks controller settings. After an explicit disarm, a
    # complete edit starts a new drain transaction.
    prepared = app.build_controller("rule", 20_000, {"lower_z": 1.2, "upper_z": 3.2, "band_hz": (100, 250)})
    with pytest.raises(ValueError, match="disarm output"):
        state.set_controller_settings("rule", {"lower_z": 1.2, "upper_z": 3.2, "band_hz": (100, 250)}, prepared)
    state.set_armed(False)
    state.set_controller_settings("rule", {"lower_z": 1.2, "upper_z": 3.2, "band_hz": (100, 250)}, prepared)
    assert state.snapshot().transition_pending
    assert not state.snapshot().armed
    with pytest.raises(ValueError, match="drain"):
        state.set_armed(True)


def test_threshold_pulse_amplitude_is_limited_for_esn_as_well_as_rule_pid():
    state = app.RuntimeState(esn_ready=True, start_paused=False, electrode_labels=("CA3", "EC"),
        analysis_channel_index=1, pulse_threshold_std=3, pulse_window_sec=10,
        controller="esn", controller_ready={"none": True, "esn": True, "rule": True, "pid": True},
        pulse_max_amplitude_v=0.25)
    state.set_mode("closed-loop")
    state.set_stim("threshold_pulse", 0.5, max_gain=10)
    state.acknowledge_drain(state.snapshot().generation)
    with pytest.raises(ValueError, match="configured safety"):
        state.set_armed(True)


@pytest.mark.parametrize("controller", ["esn", "rule", "pid"])
def test_mock_cli_starts_and_stops_with_each_selected_controller(controller):
    app_dir = Path(app.__file__).resolve().parent
    with tempfile.TemporaryDirectory() as directory:
        env = os.environ.copy()
        temp = str(Path(directory) / "tmp")
        Path(temp).mkdir()
        env["TEMP"] = temp
        env["TMP"] = temp
        result = subprocess.run(
            [sys.executable, str(app_dir / "echoChamber.py"), "--mock", "--controller", controller,
             "--start-paused", "--no-browser", "--port", "0", "--run-seconds", "0.2",
             "--record-dir", str(Path(directory) / "recordings")],
            cwd=app_dir, env=env, text=True, capture_output=True, timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Mock replay acquisition started" in result.stderr
        assert "Shutdown complete" in result.stderr


def test_mock_cli_keeps_rule_available_without_esn_artifact():
    app_dir = Path(app.__file__).resolve().parent
    with tempfile.TemporaryDirectory() as directory:
        env = os.environ.copy()
        temp = str(Path(directory) / "tmp")
        Path(temp).mkdir()
        env["TEMP"] = temp
        env["TMP"] = temp
        result = subprocess.run(
            [sys.executable, str(app_dir / "echoChamber.py"), "--mock", "--controller", "rule",
             "--model-artifact", str(Path(directory) / "missing.pkl"), "--start-paused",
             "--no-browser", "--port", "0", "--run-seconds", "0.2",
             "--record-dir", str(Path(directory) / "recordings")],
            cwd=app_dir, env=env, text=True, capture_output=True, timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert '"controller": "rule"' in result.stderr
        assert "Shutdown complete" in result.stderr
