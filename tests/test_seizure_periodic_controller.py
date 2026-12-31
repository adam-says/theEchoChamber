from __future__ import annotations

import numpy as np
import pytest

from controllers.registry import build_controller, controller_definition
from controllers.types import ControllerInput

FS = 20_000


def recording(seconds, discharges):
    """Noise with 150 Hz, 40 ms discharges starting at the given times (s)."""
    x = np.random.default_rng(0).normal(0, 0.01, round(seconds * FS))
    burst = 0.5 * np.sin(2 * np.pi * 150 * np.arange(FS // 25) / FS)
    for t in discharges:
        x[round(t * FS):round(t * FS) + burst.size] += burst
    return x


def run(settings, x, block=200, stimulate=False, first=0):
    """Pulse times (s). With stimulate, each pulse adds an artifact 20 ms later, masked as on the rig."""
    x, stim = x.copy(), np.zeros(x.size, bool)
    controller = build_controller("seizure_periodic", FS, settings)
    pulses = []
    for a in range(0, x.size, block):
        part = x[a:a + block]
        result = controller.step(ControllerInput(
            samples_mv=np.vstack((part, part)), first_sample_index=first + a, sample_rate_hz=FS,
            analysis_channel_index=0, validity_mask=np.ones(part.size, bool),
            stimulated_mask=stim[a:a + block], channel_labels=("AI0", "AI1"),
            roles=("input_1", "input_2"), latest_sample_index=first + a + part.size - 1,
            region="input", generation=1))
        for p in result.action.pulse_sample_indices:
            assert a <= p - first < a + part.size  # the output rejects any other pulse
            pulses.append(p - first)
            if stimulate:
                k = p - first + 400
                x[k:k + 20] = -24.0
                x[k + 20:k + 40] -= 0.2
                stim[k:k + 120] = True
    return np.array(pulses) / FS, controller


SEIZURE = np.arange(15, 25, 0.25)  # last discharge at 24.75 s


@pytest.mark.parametrize("frequency", [1.0, 7.3, 20.0])
def test_pulses_run_from_seizure_start_until_activity_calms_down(frequency):
    assert controller_definition("seizure_periodic").requires_calibration
    x = recording(40, SEIZURE)
    pulses, controller = run({"frequency_hz": frequency}, x, stimulate=True)
    assert 15.5 <= pulses[0] <= 15.6  # third discharge
    np.testing.assert_allclose(np.diff(pulses), 1 / frequency, atol=1.01 / FS)
    # One leftover discharge is allowed, so the 5 s count from the one before the last.
    assert 28.5 - 1 / frequency <= pulses[-1] <= 29.8
    assert controller._origin is None


def test_isolated_discharges_do_not_start_it_and_stray_ones_do_not_keep_it_going():
    assert run({}, recording(40, np.arange(15, 35, 2)))[0].size == 0
    pulses, _ = run({}, recording(60, np.r_[SEIZURE, 29.0, 35.0, 41.0, 47.0]))
    assert pulses[-1] < 34.1


def test_continuous_activity_counts_as_a_seizure():
    x = recording(40, ())
    x[15 * FS:27 * FS] += 0.5 * np.sin(2 * np.pi * 150 * np.arange(12 * FS) / FS)
    pulses, _ = run({}, x)
    assert 15.2 <= pulses[0] <= 15.3 and 30 < pulses[-1] < 32


def test_block_size_does_not_change_the_pulses():
    x = recording(40, SEIZURE)
    np.testing.assert_array_equal(run({"frequency_hz": 3}, x)[0], run({"frequency_hz": 3}, x, block=1_000)[0])


def test_reset_stops_the_train_and_keeps_calibration_only_when_asked():
    _, controller = run({}, recording(20, SEIZURE[SEIZURE < 19.5]))
    assert controller._origin is not None
    controller.reset(keep_calibration=True)
    assert controller._origin is None and controller.envelope.baseline is not None
    controller.reset()
    assert controller.envelope.baseline is None


@pytest.mark.parametrize("settings", [
    {"frequency_hz": 0}, {"frequency_hz": 20.1}, {"frequency_hz": float("nan")}, {"threshold_z": 0},
    {"start_discharges": 0}, {"start_discharges": 2.5}, {"stop_discharges": -1}, {"stop_window_s": 0},
    {"start_window_s": float("nan")}])
def test_bad_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        build_controller("seizure_periodic", FS, settings)
