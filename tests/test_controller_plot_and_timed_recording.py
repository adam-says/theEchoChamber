"""The controller-defined third chart, and recordings of a set length."""
from __future__ import annotations

from dataclasses import replace

import h5py
import numpy as np
import pytest

import echoChamber as app
from controllers.registry import build_controller, controller_definitions
from controllers.types import ControllerInput, ControllerPlot, PlotTrace
from tests.test_controller_readiness_transactions import _core, _state
from tests.test_h5_recorder_batching import _blocks

FS = 20_000


@pytest.mark.parametrize("name", [
    d.controller_id for d in controller_definitions() if d.constructor == "sample_rate"])
def test_every_controller_plot_can_be_displayed(name):
    config, core = _core(_state())
    count = config.chunk_size
    result = build_controller(name, FS, {}).step(ControllerInput(
        samples_mv=np.zeros((2, count)), first_sample_index=0, sample_rate_hz=FS,
        analysis_channel_index=0, validity_mask=np.ones(count, bool), stimulated_mask=None,
        channel_labels=("AI0", "AI1"), roles=("input_1", "input_2"),
        latest_sample_index=count - 1, region="input", generation=1))
    description, _ = core._prepare_plot(result.plot)
    assert "error" not in description["title"]
    assert bool(description["traces"]) == (name != "periodic")


def test_plot_shows_every_rule_crossing():
    controller = build_controller("rule", FS, {"upper_z": 8.0, "lower_z": 1.5})
    x = np.random.default_rng(0).normal(0, 0.01, 14 * FS)
    x[12 * FS:12 * FS + 800] += 0.5 * np.sin(2 * np.pi * 150 * np.arange(800) / FS)
    crossings, pulses = [], []
    previous = np.nan
    for first in range(0, x.size, 200):
        part = x[first:first + 200]
        result = controller.step(ControllerInput(
            samples_mv=np.vstack((part, part)), first_sample_index=first, sample_rate_hz=FS,
            analysis_channel_index=0, validity_mask=np.ones(200, bool), stimulated_mask=None,
            channel_labels=("AI0", "AI1"), roles=("input_1", "input_2"),
            latest_sample_index=first + 199, region="input", generation=1))
        activity, upper = result.plot.traces[0].values, result.plot.traces[1].values
        before = np.r_[previous, activity[:-1]]
        crossings += [first + int(i) for i in np.flatnonzero((before < upper) & (activity >= upper))]
        pulses += result.action.pulse_sample_indices
        previous = activity[-1]
    assert len(pulses) == 1 and pulses[0] == crossings[0]


def test_waveforms_and_levels_are_described_and_mistakes_only_change_the_title():
    config, core = _core(_state())
    wave = np.arange(config.chunk_size, dtype=float)
    description, rows = core._prepare_plot(ControllerPlot("Mine", (
        PlotTrace("limit", 3), PlotTrace("wave", wave, axis="right"))))
    assert description == {"title": "Mine", "traces": [
        {"label": "limit", "axis": "left", "level": 3.0}, {"label": "wave", "axis": "right", "row": 0}]}
    np.testing.assert_array_equal(rows[0], wave)
    for traces in ((PlotTrace("short", wave[:-1]),), (PlotTrace("w", wave),) * 5, (PlotTrace("x", "text"),)):
        description, rows = core._prepare_plot(ControllerPlot("Mine", traces))
        assert description["title"].startswith("Plot error") and not description["traces"]
        assert np.isnan(rows).all()


def _recorder(tmp_path):
    config = replace(app.AppConfig(record_dir=tmp_path), processing_block_ms=5.0)
    return app.H5Recorder(config, {"configuration": app.serializable_config(config)}), config


@pytest.mark.parametrize("duration_s, blocks_kept", [(0.0, 5), (0.010, 2), (0.012, 3)])
def test_recording_ends_after_the_requested_amount_of_data(tmp_path, duration_s, blocks_kept):
    recorder, config = _recorder(tmp_path)
    try:
        path = recorder.start("timed", duration_s)
        for block in _blocks(config):
            recorder.submit(block)
        assert recorder.duration_reached == (duration_s > 0)
        recorder.stop_recording()
        with h5py.File(path) as h5:
            assert h5.attrs["committed_samples"] == blocks_kept * config.chunk_size
            assert h5.attrs["complete"]
        recorder.start("untimed")
        assert not recorder.duration_reached
        recorder.stop_recording()
    finally:
        recorder.close()


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "5", None, True])
def test_invalid_duration_opens_no_file(tmp_path, bad):
    recorder, _ = _recorder(tmp_path)
    try:
        with pytest.raises(ValueError, match="duration"):
            recorder.start("bad", bad)
        assert not list(tmp_path.glob("*.h5"))
    finally:
        recorder.close()
