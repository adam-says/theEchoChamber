from types import SimpleNamespace
from threading import Event, RLock

import numpy as np

import echoChamber as app


def test_finite_ao_loads_while_disarmed_and_reuses_waveform(monkeypatch):
    calls = []
    completed = Event()
    rejected_interval = Event()
    loaded = Event()
    now = [10.0]
    snapshot = SimpleNamespace(running=True, acquiring=True, mode="control",
                               armed=False, transition_pending=False, fault=None,
                               generation=1, controller="test", trigger_refractory_s=0.5,
                               waveform_key=(1.0, 0.1, "active_high"), output_ready=False)
    def mark_loaded(key):
        snapshot.output_ready = key is not None
        if key is not None:
            loaded.set()
    state = SimpleNamespace(snapshot=lambda: snapshot, _lock=RLock(),
                            mark_waveform_loaded=mark_loaded)

    class Task:
        def __init__(self, name):
            self.ao_channels = SimpleNamespace(add_ao_voltage_chan=lambda *a, **k: None)
            self.timing = SimpleNamespace(cfg_samp_clk_timing=lambda *a, **k: calls.append(k))
            self.out_stream = SimpleNamespace()
            self.do_channels = SimpleNamespace(add_do_chan=lambda line: calls.append(line))
            self.triggers = SimpleNamespace(start_trigger=SimpleNamespace(
                cfg_dig_edge_start_trig=lambda source: calls.append(source)))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def write(self, voltage, **kwargs):
            calls.append(voltage)

        def start(self):
            calls.append("start")

        def control(self, mode):
            calls.append(mode)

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
    monkeypatch.setattr(app, "TaskMode", SimpleNamespace(TASK_COMMIT="commit"))
    monkeypatch.setattr(app, "RegenerationMode",
                        SimpleNamespace(DONT_ALLOW_REGENERATION=0, ALLOW_REGENERATION=1))
    monkeypatch.setattr(app, "AnalogSingleChannelWriter",
                        lambda *a, **k: SimpleNamespace(write_many_sample=write_waveform))
    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(app, "time", SimpleNamespace(
        monotonic=lambda: now[0], perf_counter_ns=lambda: int(now[0] * 1e9), sleep=sleep))
    ao = app.FinitePulseAo(app.AppConfig(device="Dev1"), state, publish)
    plan = app.SafetyAdmittedPulsePlan("p", 1, 0, 0, 0, np.ones(2))
    ao.start()
    try:
        assert loaded.wait(2)
        ao.submit(plan)
        # Loaded once, then armed: AO listens on PFI0, which is the trigger line, held low.
        assert calls == [0.0, {"sample_mode": "finite", "samps_per_chan": 3},
                         [1.0, 1.0, 0.0], "commit", "Dev1/port1/line0", False,
                         "/Dev1/PFI0", "start", "cancelled"]
        assert ao._cached_handle.triggers.start_trigger.retriggerable is True
        snapshot.mode, snapshot.armed = "closed-loop", True
        ao.submit(plan)
        assert completed.wait(2)
        # Fired by one edge on the trigger line; the AO task is never restarted per pulse.
        assert calls[9:] == ["reserved", True, False, "committed"]
        # Wait for the worker to release its slot before testing the interval.
        assert ao._slot.acquire(timeout=2)
        ao._slot.release()
        now[0] = 10.49
        ao.submit(plan)
        assert rejected_interval.wait(2)
        assert ao._slot.acquire(timeout=2)
        ao._slot.release()
        assert calls.count(True) == 1
        now[0] = 10.5
        completed.clear()
        ao.submit(plan)
        assert completed.wait(2)
        assert calls.count(True) == 2
        assert calls.count("start") == 1
        assert calls.count([1.0, 1.0, 0.0]) == 1
        assert calls.count("commit") == 1
        assert ao._slot.acquire(timeout=2)
        ao._slot.release()
        snapshot.armed = False
        snapshot.generation += 1
        snapshot.output_ready = False
        loaded.clear()
        snapshot.waveform_key = (0.5, 0.15, "active_low")
        assert loaded.wait(2)
        assert calls.count(True) == 2
        assert calls.count([-0.5, -0.5, -0.5, 0.0]) == 1
    finally:
        ao.stop()


def test_mock_replay_drives_pulses_through_the_finite_ao_worker(tmp_path):
    import threading
    import time

    import dataclasses
    from replay import signal_generator_pulses

    # The Test controller's dry test: signal-generator pulses on AI0, replayed through the
    # production finite-pulse worker with its NI calls simulated.
    args = app.build_parser().parse_args(
        ["--mock", "--no-browser", "--controller", "test", "--record-dir", str(tmp_path)])
    config = dataclasses.replace(app.config_from_args(args),
                                 mock_replay_data=signal_generator_pulses(10.0))
    config.validate()
    state = app.RuntimeState(
        esn_ready=False, start_paused=True, electrode_labels=config.electrode_labels,
        analysis_channel_index=config.analysis_channel_index, pulse_threshold_std=3.0,
        pulse_window_sec=10.0, controller="test", finite_output=True)
    outcomes = []

    class Core(app.ProcessingCore):
        def _publish_ui(self, *_args, **_kwargs):
            return None

        def enqueue_ao_outcome(self, outcome):
            outcomes.append(outcome)
            super().enqueue_ao_outcome(outcome)

    recorder = app.H5Recorder(config, {})
    state.set_recording(True)
    path = recorder.start("pulse-clock")
    core = Core(config, state, app.EsnRuntime(None, config), recorder, app.UiHub(1), None, app.Telemetry())
    daq = app.MockDaq(config, state, core, app.Telemetry())
    thread = threading.Thread(target=daq.run, daemon=True)
    thread.start()
    try:
        state.set_output_settings(amplitude_v=1.0, duration_ms=5.0, polarity="active_high",
                                  refractory_s=0.01)
        state.set_acquiring(True)
        state.set_mode("closed-loop")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                state.set_armed(True)
                break
            except ValueError:  # waiting for the drain and the simulated waveform load
                time.sleep(0.01)
        assert state.snapshot().armed
        while time.monotonic() < deadline and not any(o.status == "committed" for o in outcomes):
            time.sleep(0.01)
        assert any(o.status == "committed" for o in outcomes), [(o.status, o.reason) for o in outcomes]
        assert state.snapshot().fault is None
    finally:
        state.stop()
        thread.join(5)
        core.drain_ao_notifications()
        recorder.close()
    assert not thread.is_alive()

    # Each fired pulse keeps its host times in the recording, in the order they happened.
    import h5py
    with h5py.File(path) as f:
        rows = f["events/action_stages"][:]
        to_unix = int(f["events/action_stages"].attrs["clock_ns_to_unix_ns"])
    fired = rows[rows["stage"] == b"ao_commit"]
    assert fired.size
    times = np.array([[row[name] for name in app.PULSE_CLOCK_FIELDS] for row in fired])
    assert (times > 0).all() and (np.diff(times, axis=1) >= 0).all()
    assert abs(times[0, 0] + to_unix - time.time_ns()) < 60e9
