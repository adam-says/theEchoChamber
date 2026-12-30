"""Actual-core regressions for finite output and AO outcome bookkeeping."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import echoChamber as app
from controllers import ControllerAction, ControllerDiagnostics, PulseActuator, StepResult
from controllers import PulseAoOutcome


class _NoUiCore(app.ProcessingCore):
    def _publish_ui(self, *args, **kwargs):
        pass


class _PulseController:
    def __init__(self, onset: int):
        self.onset = onset

    def reset(self, keep_calibration=False):
        pass

    def drain(self):
        pass

    def step(self, inp):
        request = (self.onset,) if inp.first_sample_index <= self.onset < inp.first_sample_index + 100 else ()
        return StepResult(
            ControllerAction(kind="pulse_events", pulse_sample_indices=request),
            ControllerDiagnostics("rule", True, True, 0.0, 0.0, 1.0, 0.0,
                                  3.0, 0.0, 0.0, "ready", inp.generation),
        )


@dataclass
class _Recorder:
    blocks: list[app.RecordBlock]
    stages: list[dict]

    def submit(self, block):
        self.blocks.append(block)

    def record_action_stage(self, **stage):
        self.stages.append(stage)


def test_finite_output_has_no_streaming_lead_or_predicted_artifact_mask():
    config, _, core = _fixture(80)
    core.process(np.zeros((2, config.chunk_size)), sample_index=0)
    plan, = core.last_admitted_pulse_plans
    assert plan.target_onset_sample_index == plan.source_onset_sample_index


def _fixture(onset: int):
    config = app.AppConfig(processing_block_ms=5.0)
    config.validate()
    state = app.RuntimeState(
        esn_ready=False, start_paused=False, electrode_labels=("CA3", "EC"), analysis_channel_index=1,
        pulse_threshold_std=3.0, pulse_window_sec=10.0, controller="rule",
        controller_ready={"esn": False, "rule": True, "pid": True},
    )
    state.set_stim("threshold_pulse", 0.5)
    state.set_mode("closed-loop")
    state.acknowledge_drain(state.snapshot().generation)
    state.update_controller_calibration("rule", True)
    state.set_armed(True)
    state.set_recording(True)
    recorder = _Recorder([], [])
    core = _NoUiCore(config, state, app.EsnRuntime(None, config), recorder,
                     object(), None, app.Telemetry())
    core.controllers["rule"] = _PulseController(onset)
    return config, state, core


def _stage_until(config, core, last_source: int):
    for source_index in range(0, last_source + 1, config.chunk_size):
        _process_core_only(config, core, source_index)


def _assert_safety_equal(actual, expected):
    assert actual.previous_v == expected.previous_v
    assert tuple(actual.area_history) == tuple(expected.area_history)
    assert tuple(actual.active_history) == tuple(expected.active_history)
    assert actual.area_sum_v_s == expected.area_sum_v_s
    assert actual.area_sum_compensation == expected.area_sum_compensation
    assert actual.active_count == expected.active_count
    assert actual.consecutive_active == expected.consecutive_active


def _full_pulse_reference(config, plan, end_sample_index: int):
    safety = app.StimulusSafetyAdapter(config.safety, config.sample_rate, digital_trigger=True)
    onset = int(plan.source_onset_sample_index)
    plan_end = onset + int(plan.waveform_v.size)
    timeline_end = max(plan_end, int(end_sample_index))
    for block_start in range(0, timeline_end, config.chunk_size):
        block = np.zeros(config.chunk_size)
        overlap_start = max(onset, block_start)
        overlap_end = min(plan_end, block_start + config.chunk_size)
        if overlap_end > overlap_start:
            block[overlap_start - block_start:overlap_end - block_start] = (
                plan.waveform_v[overlap_start - onset:overlap_end - onset]
            )
        safety.process(block)
    return safety


def test_reordered_duplicate_range_outcomes_are_idempotent_in_actual_core():
    config, state, core = _fixture(880)
    _stage_until(config, core, 800)
    plan = core.last_admitted_pulse_plans[0]
    state.set_armed(False)

    # A driver completion can reach the core before an earlier queued
    # reservation notification. Duplicate completion deliveries are also
    # possible across retrying event transports. Neither may downgrade or
    # account the same source interval twice.
    outcomes = (
        PulseAoOutcome(plan.pulse_id, plan.generation, 880, 900, "committed", "test completion"),
        PulseAoOutcome(plan.pulse_id, plan.generation, 900, 980, "committed", "test completion"),
        PulseAoOutcome(plan.pulse_id, plan.generation, 880, 900, "reserved", "delayed reservation"),
        PulseAoOutcome(plan.pulse_id, plan.generation, 900, 980, "reserved", "delayed reservation"),
        PulseAoOutcome(plan.pulse_id, plan.generation, 900, 980, "committed", "duplicate completion"),
    )
    for outcome in outcomes:
        core.enqueue_ao_outcome(outcome)

    safe = _process_core_only(config, core, 900)
    _assert_safety_equal(core.safety, _full_pulse_reference(config, plan, 1_000))
    assert not np.any(safe)
    assert not core._feedback.accepted
    assert not state.snapshot().fault


def test_authoritatively_cancelled_suffixes_do_not_exhaust_pending_plan_capacity():
    """Resolved canceled AO suffixes need no future source output accounting."""
    actuator = PulseActuator(pulse_duration_ms=5.0, pulse_frequency_hz=100.0,
                             refractory_s=0.0, waveform="sine")
    actuator.arm()
    validity = np.ones(100, dtype=bool)
    plans_seen = []

    # Each source block accounts the first 20 samples of a pulse. The AO owner
    # confirms that prefix and authoritatively cancels the remaining 80 before
    # the next source interval is processed. The canceled suffix must not keep
    # consuming one of the bounded 64 admitted-plan slots.
    for index in range(70):
        source_start = index * 100
        result = actuator.process(
            ControllerAction(kind="pulse_events", pulse_sample_indices=(source_start,)),
            first_sample_index=source_start, sample_count=100, sample_rate_hz=20_000.0,
            armed=True, validity_mask=validity, amplitude_v=0.5, generation=index,
            scheduler_lead_samples=2_000,
        )
        assert len(result.pulse_plans) == 1, f"plan {index} was rejected: {result.pulse_events!r}"
        plan = result.pulse_plans[0]
        plans_seen.append(plan.pulse_id)
        actuator.apply_ao_outcome(PulseAoOutcome(
            plan.pulse_id, index, plan.target_onset_sample_index,
            plan.target_onset_sample_index + 20, "committed",
            "confirmed prefix", plan.source_onset_sample_index,
            plan.target_onset_sample_index,
        ))
        actuator.apply_ao_outcome(PulseAoOutcome(
            plan.pulse_id, index, plan.target_onset_sample_index + 20,
            plan.target_onset_sample_index + 100, "cancelled",
            "uncommitted suffix canceled", plan.source_onset_sample_index,
            plan.target_onset_sample_index,
        ))
        actuator.mark_source_accounted(source_start, 20, committed_only=True)

    assert len(plans_seen) == 70
    assert len(set(plans_seen)) == 70
    # The subsequent source interval contains no output for a canceled suffix;
    # advancing it may age zero history but must not be required to free plans.
    assert len(actuator._pulses) == 0


def test_h5_ao_outcome_preserves_original_origin_and_both_absolute_range_bounds(tmp_path):
    """Outcome provenance survives a controller switch and a nonempty reason."""
    import h5py

    config = app.AppConfig(record_dir=tmp_path, processing_block_ms=5.0)
    config.validate()
    state = app.RuntimeState(
        esn_ready=False, start_paused=False, electrode_labels=("CA3", "EC"), analysis_channel_index=1,
        pulse_threshold_std=3.0, pulse_window_sec=10.0, controller="rule",
        controller_ready={"esn": False, "rule": True, "pid": True},
        trigger_duration_ms=5.0,  # long enough to continue into the next block
    )
    state.set_stim("threshold_pulse", 0.5)
    state.set_mode("closed-loop")
    state.acknowledge_drain(state.snapshot().generation)
    state.update_controller_calibration("rule", True)
    state.set_armed(True)
    state.set_recording(True)
    recorder = app.H5Recorder(config, {"test": "pulse-origin-provenance"})
    path = recorder.start("pulse-origin")
    core = _NoUiCore(config, state, app.EsnRuntime(None, config), recorder,
                     object(), None, app.Telemetry())
    core.controllers["rule"] = _PulseController(80)
    try:
        _, first_safe, _, reason = core.process(
            np.zeros((2, config.chunk_size), dtype=np.float64), sample_index=0,
            input_is_electrode_mV=True, input_roles=("CA3", "Cortex"),
            input_labels=("CA3", "EC"), input_analysis_channel_index=1,
        )
        assert reason is None
        plan = core.last_admitted_pulse_plans[0]
        assert (plan.generation, plan.source_onset_sample_index,
                plan.target_onset_sample_index, plan.latest_sample_index) == (
                    state.snapshot().generation, 80, 80, 99)
        core.enqueue_ao_outcome(PulseAoOutcome(
            plan.pulse_id, plan.generation, plan.target_onset_sample_index,
            plan.target_onset_sample_index + plan.waveform_v.size, "reserved",
            "writer accepted the original plan", plan.source_onset_sample_index,
            plan.target_onset_sample_index, controller_id="rule",
            latest_sample_index=plan.latest_sample_index,
        ))
        state.set_armed(False)
        assert state.set_controller("pid")
        _, second_safe, _, reason = core.process(
            np.zeros((2, config.chunk_size), dtype=np.float64), sample_index=100,
            input_is_electrode_mV=True, input_roles=("CA3", "Cortex"),
            input_labels=("CA3", "EC"), input_analysis_channel_index=1,
        )
        assert reason is None
        assert np.any(first_safe) and not np.any(second_safe)
    finally:
        recorder.close()

    with h5py.File(path, "r") as recording:
        rows = recording["events/action_stages"][:]
    reserved = [row for row in rows
                if row["stage"].decode().rstrip("\x00") == "ao_reserved"]
    possible = [row for row in rows
                if row["stage"].decode().rstrip("\x00") == "possible_accounted"]
    assert len(reserved) == 1, rows
    assert len(possible) == 1, rows
    row = reserved[0]
    fields = set(rows.dtype.names or ())
    problems = []
    if "range_end_sample_index" not in fields:
        problems.append("sparse action-stage schema has no absolute AO range end field")
    if int(row["sample_index"]) != 80:
        problems.append("sample_index is not the absolute AO range start")
    if "range_end_sample_index" in fields and int(row["range_end_sample_index"]) != 180:
        problems.append("AO range end is not the exclusive absolute sample 180")
    if int(row["generation"]) != plan.generation:
        problems.append("AO outcome was relabeled with the current controller generation")
    if row["controller"].decode().rstrip("\x00") != "rule":
        problems.append("AO outcome was relabeled with the current controller instead of its origin")
    if int(row["source_sample_index"]) != 80:
        problems.append("source onset was not preserved as a source coordinate")
    if int(row["target_sample_index"]) != 80:
        problems.append("AO target onset was not preserved separately from source onset")
    if int(row["latest_sample_index"]) != 99:
        problems.append("latest source sample used by the pulse proposal was not preserved")
    if row["reason"].decode().rstrip("\x00") != "writer accepted the original plan":
        problems.append("nonempty outcome reason was lost while encoding AO range")
    possible_row = possible[0]
    if int(possible_row["generation"]) != plan.generation:
        problems.append("possible-accounted provenance used the switched controller generation")
    if possible_row["controller"].decode().rstrip("\x00") != "rule":
        problems.append("possible-accounted provenance used the switched controller identity")
    if int(possible_row["source_sample_index"]) != 80:
        problems.append("possible-accounted source onset was mislabeled as its source interval")
    if int(possible_row["target_sample_index"]) != 80:
        problems.append("possible-accounted target onset was recomputed from current lead")
    if int(possible_row["sample_index"]) != 100:
        problems.append("possible-accounted sample_index is not AO range start for the source tail")
    if "range_end_sample_index" in fields and int(possible_row["range_end_sample_index"]) != 180:
        problems.append("possible-accounted AO range end does not match the admitted tail")
    assert not problems, "\n".join(problems)


def _process_core_only(config, core, source_index: int):
    _, safe, _, reason = core.process(
        np.zeros((2, config.chunk_size), dtype=np.float64), sample_index=source_index,
        input_is_electrode_mV=True, input_roles=("CA3", "Cortex"),
        input_labels=("CA3", "EC"), input_analysis_channel_index=1,
    )
    assert reason is None
    return safe.reshape(-1)
