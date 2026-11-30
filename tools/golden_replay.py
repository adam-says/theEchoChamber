#!/usr/bin/env python3
"""Golden replay check: prove a refactor did not change closed-loop behaviour.

Drives the real config parser, RuntimeState, ProcessingCore and H5Recorder
through the same finite-pulse path RealDaq uses, with a
fake NI task that commits every pulse at once. Replays the sample recording
block by block on a virtual clock, so results are deterministic.

    python tools/golden_replay.py --write tools/golden/replay_golden.json
    python tools/golden_replay.py --check tools/golden/replay_golden.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import echoChamber as app  # noqa: E402
from controllers import PulseAoOutcome  # noqa: E402
from replay import signal_generator_pulses  # noqa: E402

# Constructor settings per case; None keeps the registry defaults (PID defaults are all-zero gains).
CASES: dict[str, dict[str, Any] | None] = {
    "rule": None,
    "pid": {"kp": 0.4, "ki": 0.1, "kd": 0.02, "target_z": 0.0, "direction": 1,
            "max_rate_hz": 2.0, "update_ms": 5.0, "derivative_tau_s": 0.02},
    "esn": None,
    "test": None,
}


class _HeadlessCore(app.ProcessingCore):
    def _publish_ui(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _h5_digest(path: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    with h5py.File(path, "r") as handle:
        def visit(name: str, item: Any) -> None:
            if isinstance(item, h5py.Dataset):
                data = item[()]
                if data.dtype.names and data.ndim == 1:
                    # Event rows are appended from two threads; compare them as a set.
                    data = np.asarray(sorted(row.tobytes() for row in data))
                digests[name] = _sha(data)
        handle.visititems(visit)
    return digests


def run_case(controller: str, seconds: float) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="golden-") as tmp:
        extra: list[str] = []
        if CASES[controller] is not None:
            settings_path = Path(tmp) / "settings.json"
            settings_path.write_text(json.dumps(CASES[controller]))
            extra = ["--controller-config", str(settings_path)]
        args = app.build_parser().parse_args([
            "--mock", "--no-browser", "--controller", controller, "--record-dir", tmp, *extra])
        config = app.config_from_args(args)
        config.validate()
        esn = app.EsnRuntime(config.model_artifact, config)
        state = app.RuntimeState(
            esn_ready=esn.ready, start_paused=True, electrode_labels=config.electrode_labels,
            analysis_channel_index=config.analysis_channel_index,
            pulse_threshold_std=config.pulse_threshold_std, pulse_window_sec=config.pulse_window_sec,
            pulse_polarity=config.pulse_polarity, controller=config.controller,
            controller_settings=config.controller_settings,
            pulse_max_amplitude_v=config.safety.max_command_v,
            trigger_duration_ms=config.trigger_duration_ms, trigger_polarity=config.trigger_polarity,
            trigger_refractory_s=config.trigger_refractory_s, finite_output=True)
        recorder = app.H5Recorder(config, {"application": "golden_replay"})
        core = _HeadlessCore(config, state, esn, recorder, app.UiHub(1), None, app.Telemetry())

        pulses: list[list[Any]] = []

        def submit(plan: Any) -> None:
            # Fake NI finite task: every admitted pulse starts and completes at once.
            pulses.append([plan.source_onset_sample_index, plan.target_onset_sample_index,
                           _sha(plan.waveform_v)])
            for status in ("reserved", "committed"):
                core.enqueue_ao_outcome(PulseAoOutcome(
                    plan.pulse_id, plan.generation, plan.target_onset_sample_index,
                    plan.target_onset_sample_index + plan.waveform_v.size, status, "golden",
                    plan.source_onset_sample_index, plan.target_onset_sample_index,
                    plan.latest_sample_index, controller))

        # The Test controller is for dry tests with a signal generator on AI0, not LFP replay.
        replay = (signal_generator_pulses(seconds, config.sample_rate) if controller == "test"
                  else config.mock_replay_data or app.load_mock_replay(
                      config.mock_replay, config.electrode_labels, config.sample_rate))
        path = recorder.start("golden")
        state.set_recording(True)
        state.set_acquiring(True)
        state.set_mode("closed-loop")
        state.set_output_settings(amplitude_v=1.0, duration_ms=config.trigger_duration_ms,
                                  polarity=config.trigger_polarity,
                                  refractory_s=config.trigger_refractory_s)
        chunk = config.chunk_size
        blocks = int(seconds * config.sample_rate) // chunk
        diag = hashlib.sha256()
        safe_hash = hashlib.sha256()
        armed_at = None
        for block in range(blocks):
            start = block * chunk
            # Unpaced replay outruns the HDF5 writer; give it time, as real-time pacing would.
            while recorder.backlog > 100 and not recorder.error:
                time.sleep(0.001)
            snapshot = state.snapshot()
            # What the idle FinitePulseAo worker does between pulses.
            if snapshot.transition_pending and snapshot.fault is None:
                state.acknowledge_drain(snapshot.generation)
            if not snapshot.armed:
                state.mark_waveform_loaded(state.snapshot().waveform_key)
                try:
                    state.set_armed(True)
                    armed_at = start if armed_at is None else armed_at
                except ValueError:
                    pass
            _, safe, _, _ = core.process(
                np.asarray(replay.electrode_mV[:, start:start + chunk], dtype=np.float64),
                sample_index=start,
                input_is_electrode_mV=True,
                raw_ai_V=np.asarray(replay.raw_V[:, start:start + chunk], dtype=np.float64),
                input_roles=("input_1", "input_2"), input_labels=snapshot.electrode_labels,
                input_analysis_channel_index=snapshot.analysis_channel_index,
                submit_pulse=submit)
            safe_hash.update(np.ascontiguousarray(safe).tobytes())
            diag.update(json.dumps(app.json_safe(core._last_diagnostics), sort_keys=True,
                                   default=str).encode())
        core.drain_ao_notifications()
        state.set_recording(False)
        recorder.stop_recording()
        recorder.close()
        final = state.snapshot()
        return {
            "blocks": blocks, "armed_at_sample": armed_at, "fault": final.fault,
            "pulse_count": len(pulses), "pulses": pulses,
            "safe_output_sha256": safe_hash.hexdigest(), "diagnostics_sha256": diag.hexdigest(),
            "h5": _h5_digest(path),
        }


def compare(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    problems = []
    for case, want in expected["cases"].items():
        got = actual["cases"].get(case, {})
        for key, value in want.items():
            if key == "h5":
                for name, digest in value.items():
                    if got.get("h5", {}).get(name) != digest:
                        problems.append(f"{case}: H5 dataset {name} changed")
                for name in set(got.get("h5", {})) - set(value):
                    problems.append(f"{case}: new H5 dataset {name}")
            elif got.get(key) != value:
                problems.append(f"{case}: {key} changed ({value!r:.80} -> {got.get(key)!r:.80})")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--only", nargs="*", choices=tuple(CASES))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    expected = json.loads(args.check.read_text()) if args.check else None
    seconds = expected["seconds"] if expected else args.seconds
    names = args.only or (tuple(expected["cases"]) if expected else tuple(CASES))
    result = {"seconds": seconds, "cases": {}}
    for name in names:
        result["cases"][name] = run_case(name, seconds)
        case = result["cases"][name]
        print(f"{name}: {case['pulse_count']} pulses, armed at {case['armed_at_sample']}, "
              f"fault={case['fault']}")
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(result, indent=1))
        print(f"wrote {args.write}")
        return 0
    if args.only:
        expected["cases"] = {k: v for k, v in expected["cases"].items() if k in names}
    problems = compare(expected, result)
    print("\n".join(problems) if problems else "golden replay matches")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
