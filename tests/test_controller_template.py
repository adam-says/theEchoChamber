from __future__ import annotations

import numpy as np

from controllers.template import NewControllerTemplate
from controllers.types import ControllerInput


def block(values, first, *, fs=1_000.0, valid=None, stimulated=None):
    selected = np.asarray(values, dtype=np.float64)
    count = selected.size
    return ControllerInput(
        samples_mv=np.vstack((selected, np.zeros(count))),
        first_sample_index=first,
        sample_rate_hz=fs,
        analysis_channel_index=0,
        validity_mask=(np.ones(count, dtype=bool) if valid is None else np.asarray(valid, bool)),
        stimulated_mask=(None if stimulated is None else np.asarray(stimulated, bool)),
        channel_labels=("AI0", "AI1"),
        roles=("input_1", "input_2"),
        latest_sample_index=first + count - 1,
        region="test",
        generation=1,
    )


def test_template_triggers_after_ten_continuous_milliseconds_across_blocks():
    controller = NewControllerTemplate(1_000.0)

    first = controller.step(block(np.ones(6), 100))
    second = controller.step(block(np.ones(6), 106))

    assert first.action.kind == "none"
    assert second.action.kind == "pulse_events"
    assert second.action.pulse_sample_indices == (109,)


def test_template_latches_until_signal_returns_to_zero():
    controller = NewControllerTemplate(1_000.0)

    first = controller.step(block(np.ones(20), 0))
    held_high = controller.step(block(np.ones(20), 20))
    controller.step(block(np.zeros(1), 40))
    rearmed = controller.step(block(np.ones(10), 41))

    assert first.action.pulse_sample_indices == (9,)
    assert held_high.action.kind == "none"
    assert rearmed.action.pulse_sample_indices == (50,)


def test_template_does_not_count_invalid_or_stimulated_samples():
    controller = NewControllerTemplate(1_000.0)
    controller.step(block(np.ones(8), 0))
    interrupted = controller.step(
        block(np.ones(3), 8, valid=[True, False, True], stimulated=[False, False, False]))
    after_interruption = controller.step(block(np.ones(9), 11))
    completes_new_run = controller.step(block(np.ones(1), 20))

    assert interrupted.action.kind == "none"
    assert after_interruption.action.pulse_sample_indices == (19,)
    assert completes_new_run.action.kind == "none"

