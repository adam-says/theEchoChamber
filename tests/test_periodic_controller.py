from __future__ import annotations

import numpy as np
import pytest

from controllers.registry import build_controller, controller_definition
from controllers.types import ControllerInput


def run(controller, values, first=0, block=200):
    pulses = []
    for start in range(0, values.size, block):
        part = values[start:start + block]
        result = controller.step(ControllerInput(
            samples_mv=np.vstack((part, part)), first_sample_index=first + start,
            sample_rate_hz=20_000.0, analysis_channel_index=0,
            validity_mask=np.ones(part.size, bool), stimulated_mask=None,
            channel_labels=("AI0", "AI1"), roles=("input_1", "input_2"),
            latest_sample_index=first + start + part.size - 1, region="input", generation=1))
        pulses += result.action.pulse_sample_indices
    return pulses


def test_pulses_follow_the_frequency_and_ignore_the_input():
    assert controller_definition("periodic").display_name == "Periodic pulsing (open-loop)"
    noise = np.random.default_rng(0).normal(0, 1000, 200_000)
    controller = build_controller("periodic", 20_000.0, {"frequency_hz": 3.0})
    pulses = run(controller, noise, first=1_000)
    # 3 Hz is 6666.67 samples: whole-sample rounding, no drift, first pulse one interval in.
    assert pulses == [1_000 + round(n * 20_000 / 3) for n in range(1, 30)]
    controller.reset()
    assert run(controller, np.zeros(200_000), first=1_000) == pulses


@pytest.mark.parametrize("frequency", [0.0, -1.0, 20.1, float("nan")])
def test_frequency_outside_what_the_output_can_follow_is_rejected(frequency):
    with pytest.raises(ValueError):
        build_controller("periodic", 20_000.0, {"frequency_hz": frequency})
