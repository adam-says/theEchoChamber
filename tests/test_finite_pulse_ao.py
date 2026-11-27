from types import SimpleNamespace
from threading import Event, RLock

import numpy as np
import pytest

import echoChamber as app


@pytest.mark.parametrize("reuse", [False, True])
def test_finite_ao_is_idle_until_armed_and_ends_at_zero(monkeypatch, reuse):
    calls = []
    completed = Event()
    rejected_interval = Event()
    now = [10.0]
    snapshot = SimpleNamespace(running=True, acquiring=True, mode="control",
                               armed=False, transition_pending=False, fault=None,
                               generation=1, controller="test", trigger_refractory_s=0.5)
    state = SimpleNamespace(snapshot=lambda: snapshot, _lock=RLock())

    class Task:
        def __init__(self, name):
            self.ao_channels = SimpleNamespace(add_ao_voltage_chan=lambda *a, **k: None)
            self.timing = SimpleNamespace(cfg_samp_clk_timing=lambda *a, **k: calls.append(k))
            self.out_stream = SimpleNamespace()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def write(self, voltage, **kwargs):
            calls.append(voltage)

        def start(self):
            calls.append("start")

        def is_task_done(self):
            return True

        def stop(self):
            calls.append("stop")

    def write_waveform(waveform, **kwargs):
        calls.append(waveform.tolist())
        return waveform.size

    def publish(outcome):
        calls.append(outcome.status)
        if "onset-to-onset" in outcome.reason:
            rejected_interval.set()
        if outcome.status == "committed":
            completed.set()

    monkeypatch.setattr(app, "nidaqmx", SimpleNamespace(Task=Task))
    monkeypatch.setattr(app, "AcquisitionType", SimpleNamespace(FINITE="finite"))
    monkeypatch.setattr(app, "RegenerationMode",
                        SimpleNamespace(DONT_ALLOW_REGENERATION=0, ALLOW_REGENERATION=1))
    monkeypatch.setattr(app, "AnalogSingleChannelWriter",
                        lambda *a, **k: SimpleNamespace(write_many_sample=write_waveform))
    monkeypatch.setattr(app, "time", SimpleNamespace(
        monotonic=lambda: now[0], perf_counter_ns=lambda: int(now[0] * 1e9)))
    ao = app.FinitePulseAo(app.AppConfig(reuse_finite_ao=reuse), state, publish)
    plan = app.SafetyAdmittedPulsePlan("p", 1, 0, 0, 0, np.ones(2))
    ao.start()
    try:
        ao.submit(plan)
        assert calls == [0.0, "cancelled"]
        snapshot.mode, snapshot.armed = "closed-loop", True
        ao.submit(plan)
        assert completed.wait(2)
        assert calls[2:] == ([{"sample_mode": "finite", "samps_per_chan": 3},
                              [1.0, 1.0, 0.0], "reserved", "start"]
                             + (["stop"] if reuse else []) + ["committed"])
        # Wait for the worker to release its slot before testing the interval.
        assert ao._slot.acquire(timeout=2)
        ao._slot.release()
        if reuse:
            now[0] = 10.5
            completed.clear()
            ao.submit(plan)
            assert completed.wait(2)
            assert calls.count([1.0, 1.0, 0.0]) == 1
            assert calls.count("start") == 2
            return
        now[0] = 10.49
        ao.submit(plan)
        assert rejected_interval.wait(2)
        assert ao._slot.acquire(timeout=2)
        ao._slot.release()
        assert calls.count("start") == 1
        now[0] = 10.5
        completed.clear()
        ao.submit(plan)
        assert completed.wait(2)
        assert calls.count("start") == 2
    finally:
        ao.stop()
