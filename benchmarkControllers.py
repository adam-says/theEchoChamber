"""Reproducible benchmarks that exercise the production processing core.

Every case drives ``ProcessingCore.process`` the way ``RealDaq`` does: finite
pulses, one admitted pulse plan per ``submit_pulse`` call.

* Paced runs feed one block per block period of wall time and hand pulses to
  the production ``FinitePulseAo`` worker with its NI calls simulated.
* Unpaced runs process as fast as possible. Pulses go to ``_VirtualFinitePulseAo``,
  which applies the worker's admission rules on the source sample clock, so a
  replay faster than real time does not reject pulses the rig would play.
"""
from __future__ import annotations

import asyncio
import csv
import gc
import hashlib
import json
import math
import platform
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator
from urllib.parse import urlsplit, urlunsplit

import h5py
import numpy as np
import websockets

import echoChamber as app
from replay import ReplayData, load_replay


REPLAY_DIRECTORY = Path(__file__).resolve().parent / "recordings" / "ca3_slow_waves"
DEFAULT_TRACES = tuple(
    REPLAY_DIRECTORY / f"{name}.h5"
    for name in ("2026_05_29_0001", "2026_08_05_0000", "2026_08_06_0000")
)
CONTROLLERS = ("rule", "pid", "esn")
EXPECTED_CONTROLLERS = CONTROLLERS
PID_SYNTHETIC_CONFIG = Path(__file__).resolve().parent / "controller_configs" / "pid_synthetic_demo.json"
BLOCK_SAMPLES = 100
REFERENCE_COVERAGE = {
    "duration_seconds": 1800.0,
    "processed_blocks": 360_000,
    "source_samples": 36_000_000,
    "sample_rate_hz": 20_000.0,
    "block_samples": BLOCK_SAMPLES,
    "block_ms": 5.0,
    "deadline_ms": 5.0,
}
FAULT_CONTEXT_BLOCKS = 32
PULSE_TERMINAL = {"committed", "cancelled", "write_unknown"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_sources(paths: Iterable[Path]) -> list[ReplayData]:
    result = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"replay file not found: {path}. Import the canonical ABF files into "
                "recordings/ca3_slow_waves; see docs/replay_import.md."
            )
        replay = load_replay(path)
        if not np.isclose(replay.sample_rate_hz, 20_000):
            raise ValueError(f"{path} has {replay.sample_rate_hz:g} Hz; expected 20000 Hz")
        if replay.channel_roles.count("CA3") != 1 or replay.channel_roles.count("Cortex") != 1:
            raise ValueError(f"{path} must map CA3 and Cortex roles")
        result.append(replay)
    return result


def json_safe(value: Any) -> Any:
    """Convert paths, NumPy scalars, and non-finite values to strict JSON values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_progress(path: Path | None, value: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(json_safe(value), allow_nan=False, separators=(",", ":")) + "\n")


def parse_ui_packet(packet: str) -> dict[str, Any]:
    """Parse the browser wire format strictly; Python's NaN extension is invalid JSON."""
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")
    decoded = json.loads(packet, parse_constant=reject_constant)
    if not isinstance(decoded, dict):
        raise ValueError("UI packet must be a JSON object")
    return decoded


@dataclass
class RunMetrics:
    case_id: str
    source_name: str
    controller: str
    sample_rate_hz: float
    block_samples: int
    block_ms: float
    deadline_ms: float
    paced: bool = False
    simulation: bool = False
    source_samples: int = 0
    source_index_gap_samples: int = 0
    source_availability_lag_median_ms: float = 0.0
    source_availability_lag_p95_ms: float = 0.0
    source_availability_lag_max_ms: float = 0.0
    processed_blocks: int = 0
    duration_source_s: float = 0.0
    run_wall_s: float = 0.0
    process_median_ms: float = 0.0
    process_p95_ms: float = 0.0
    process_p99_ms: float = 0.0
    process_max_ms: float = 0.0
    process_thread_cpu_median_ms: float = 0.0
    process_thread_cpu_p95_ms: float = 0.0
    process_thread_cpu_max_ms: float = 0.0
    deadline_exceeded_blocks: int = 0
    gc_pause_count: int = 0
    gc_pause_max_ms: float = 0.0
    component_timings_ms: dict[str, dict[str, float | int]] = field(default_factory=dict)
    recorder_backpressure_wait_count: int = 0
    recorder_backpressure_wait_ms: float = 0.0
    recorder_max_backlog: int = 0
    recording_completed: bool = False
    recording_committed_samples: int = 0
    max_requested_rate_hz: float = 0.0
    requested_rate_blocks: int = 0
    actuator_rate_phase_reset_count: int = 0
    requested_pulse_events: int = 0
    rendered_pulse_events: int = 0
    rejected_pulse_events: int = 0
    unclassified_pulse_events: int = 0
    ao_pulses_submitted: int = 0
    ao_pulses_committed: int = 0
    ao_pulses_cancelled: int = 0
    ao_pulses_write_unknown: int = 0
    ao_pulses_unresolved: int = 0
    pulse_commit_samples: int = 0
    pulse_request_ids: list[str] = field(default_factory=list)
    pulse_rejected_ids: list[str] = field(default_factory=list)
    pulse_commit_ids: list[str] = field(default_factory=list)
    ui_packets_submitted: int = 0
    ui_packets_consumed: int = 0
    browser_ui_required: bool = False
    browser_connected: bool = False
    browser_disconnect_count: int = 0
    browser_disconnected_duration_ms: float = 0.0
    browser_connected_at_finish: bool = False
    last_controller_ready: bool = False
    last_controller_calibrated: bool = False
    last_controller_z_score: float | None = None
    last_controller_reason: str = ""
    runtime_fault: str | None = None
    fault_context: list[dict[str, Any]] = field(default_factory=list)
    physical_pulse_claims: bool = False
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- acceptance

def acceptance_failures(metrics: RunMetrics) -> list[str]:
    """Runtime checks that apply to both diagnostics and full cases."""
    failures: list[str] = []
    if metrics.runtime_fault:
        failures.append(f"runtime fault was latched: {metrics.runtime_fault}")
    if metrics.processed_blocks <= 0:
        failures.append("no processing blocks completed")
    if metrics.source_index_gap_samples:
        failures.append("source data has an index gap")
    if not np.isfinite(metrics.process_p99_ms) or metrics.process_p99_ms >= metrics.deadline_ms / 2:
        failures.append(f"process p99 is not below {metrics.deadline_ms / 2:g} ms")
    if not np.isfinite(metrics.process_max_ms) or metrics.process_max_ms >= metrics.deadline_ms:
        failures.append("maximum process time reached or exceeded the block deadline")
    if metrics.deadline_exceeded_blocks:
        failures.append("one or more blocks exceeded the processing deadline")
    if metrics.ao_pulses_unresolved:
        failures.append("an admitted pulse never reached a committed or cancelled outcome")
    if metrics.ao_pulses_write_unknown:
        failures.append("a finite AO pulse ended with an unknown output state")
    if not metrics.recording_completed:
        failures.append("HDF5 recorder did not finalize as complete")
    if metrics.recording_committed_samples != metrics.processed_blocks * metrics.block_samples:
        failures.append("recorded sample count does not match submitted processing blocks")
    # A run shorter than a few UI intervals (0.1 s) may finish before any packet is due.
    if metrics.run_wall_s >= 0.5 and (not metrics.ui_packets_submitted or not metrics.ui_packets_consumed):
        failures.append("UI packets were not submitted and consumed")
    if metrics.browser_ui_required and not metrics.browser_connected:
        failures.append("required browser UI never connected")
    if metrics.browser_ui_required and metrics.browser_disconnect_count:
        failures.append("required browser UI disconnected during the run")
    if metrics.browser_ui_required and not metrics.browser_connected_at_finish:
        failures.append("required browser UI was disconnected at run completion")
    if (metrics.unclassified_pulse_events
            or metrics.requested_pulse_events != metrics.rendered_pulse_events + metrics.rejected_pulse_events):
        failures.append("requested pulse events were not all categorized as rendered or rejected")
    return failures


def _observed_coverage(metrics: RunMetrics) -> dict[str, float | int]:
    return {
        "duration_seconds": float(metrics.duration_source_s),
        "processed_blocks": int(metrics.processed_blocks),
        "source_samples": int(metrics.source_samples),
        "sample_rate_hz": float(metrics.sample_rate_hz),
        "block_samples": int(metrics.block_samples),
        "block_ms": float(metrics.block_ms),
        "deadline_ms": float(metrics.deadline_ms),
    }


def _full_duration(observed_s: float) -> bool:
    expected = float(REFERENCE_COVERAGE["duration_seconds"])
    tolerance = 1 / float(REFERENCE_COVERAGE["sample_rate_hz"]) + 2 * math.ulp(expected)
    return math.isfinite(observed_s) and observed_s >= expected - tolerance


def _coverage_failures(metrics: RunMetrics) -> list[str]:
    observed = _observed_coverage(metrics)
    failures = []
    for key, expected in REFERENCE_COVERAGE.items():
        actual = observed[key]
        if key == "duration_seconds":
            matches = _full_duration(float(actual)) and abs(float(actual) - expected) <= 1e-3
        else:
            matches = actual == expected
        if not matches:
            failures.append(f"full replay coverage {key} is {actual}, expected {expected}")
    return failures


def acceptance_scope(run_kind: str, metrics: RunMetrics, requested_scope: str | None = None) -> str:
    """Classify intentional short runs as diagnostics, malformed full runs as failures."""
    if run_kind not in {"matrix", "paced"} or requested_scope == "diagnostic_prefix":
        return "diagnostic_prefix"
    if requested_scope is None and not _full_duration(float(metrics.duration_source_s)):
        return "diagnostic_prefix"
    return "paced_30min_case" if run_kind == "paced" else "full_replay_case"


def evaluate_case_acceptance(metrics: RunMetrics, run_kind: str,
                             requested_scope: str | None = None) -> dict[str, Any]:
    """Separate mode-independent runtime checks from duration-scoped acceptance."""
    scope = acceptance_scope(run_kind, metrics, requested_scope)
    runtime_failures = acceptance_failures(metrics)
    coverage_failures = _coverage_failures(metrics)
    if scope == "diagnostic_prefix":
        full_failures: list[str] = []
        full_passed: bool | None = None
    else:
        full_failures = [*runtime_failures, *coverage_failures]
        full_passed = not full_failures
    return {
        "case_id": metrics.case_id,
        "scope": scope,
        "runtime_checks_passed": not runtime_failures,
        "runtime_failures": runtime_failures,
        "coverage": {"required": dict(REFERENCE_COVERAGE), "observed": _observed_coverage(metrics),
                     "complete": not coverage_failures, "failures": coverage_failures},
        "full_acceptance_status": ("NOT EVALUATED" if full_passed is None
                                   else "PASS" if full_passed else "FAIL"),
        "full_acceptance_passed": full_passed,
        "passed": full_passed,
        "failures": full_failures if full_passed is not None else runtime_failures,
    }


def failed_case_acceptance(case_id: str, failure: dict[str, Any], requested_scope: str) -> dict[str, Any]:
    reason = f"{failure.get('exception_type', 'Exception')}: {failure.get('message', 'case failed')}"
    full_passed = False if requested_scope != "diagnostic_prefix" else None
    return {
        "case_id": case_id,
        "scope": requested_scope,
        "runtime_checks_passed": False,
        "runtime_failures": [reason],
        "coverage": {"required": dict(REFERENCE_COVERAGE), "observed": None,
                     "complete": False, "failures": ["case produced no complete coverage metrics"]},
        "full_acceptance_status": "FAIL" if full_passed is False else "NOT EVALUATED",
        "full_acceptance_passed": full_passed,
        "passed": full_passed,
        "failures": [reason],
    }


def evaluate_collection_acceptance(run_kind: str, metrics: list[RunMetrics],
                                   case_failures: list[dict[str, Any]], *,
                                   requested_scope: str, finalized: bool) -> dict[str, Any]:
    """Keep the nine-case matrix / three-controller paced gate separate from case scope."""
    if run_kind not in {"matrix", "paced"} or requested_scope == "diagnostic_prefix":
        return {"collection_kind": run_kind, "status": "NOT EVALUATED", "full_acceptance_passed": None,
                "required": None, "observed": None, "failures": []}
    matrix = run_kind == "matrix"
    required = {
        "case_count": 9 if matrix else 3,
        "controller_count": 3,
        "controllers": list(EXPECTED_CONTROLLERS),
        "trace_count": 3 if matrix else None,
        "unique_source_controller_pairs": 9 if matrix else 3,
    }
    sources = {item.source_name for item in metrics}
    controllers = {item.controller for item in metrics}
    pairs = {(item.source_name, item.controller) for item in metrics}
    cases = [evaluate_case_acceptance(item, run_kind, requested_scope) for item in metrics]
    failed_ids = [item["case_id"] for item in cases if item["full_acceptance_passed"] is False]
    observed = {
        "completed_case_count": len(metrics),
        "failed_case_count": len(case_failures),
        "full_scope_case_count": sum(item["scope"] != "diagnostic_prefix" for item in cases),
        "source_count": len(sources),
        "source_names": sorted(sources),
        "controller_count": len(controllers),
        "controllers": sorted(controllers),
        "unique_source_controller_pairs": len(pairs),
        "full_acceptance_passed_case_count": sum(item["full_acceptance_passed"] is True for item in cases),
        "failed_full_acceptance_case_ids": failed_ids,
    }
    failures = []
    if case_failures:
        failures.append(f"{len(case_failures)} case(s) failed before producing metrics")
    runtime_failed = [item.case_id for item in metrics if acceptance_failures(item)]
    if runtime_failed:
        failures.append(f"runtime checks failed for {len(runtime_failed)} completed case(s)")
    if failed_ids:
        failures.append(f"full acceptance failed for {len(failed_ids)} completed case(s)")
    complete = (len(metrics) == required["case_count"] and not case_failures
                and controllers == set(EXPECTED_CONTROLLERS)
                and len(pairs) == required["unique_source_controller_pairs"]
                and (not matrix or len(sources) == 3)
                and all(item["scope"] != "diagnostic_prefix" for item in cases)
                and all(item["full_acceptance_passed"] is True for item in cases))
    if not complete:
        failures.append("full matrix requires all 9 source/controller cases across 3 traces" if matrix
                        else "paced collection requires one full 30-minute case for each of 3 controllers")
    if not finalized:
        status, passed = "IN PROGRESS", None
    elif failures:
        status = "FAIL" if runtime_failed or case_failures or failed_ids else "INCOMPLETE"
        passed = False
    else:
        status, passed = "PASS", True
    return {"collection_kind": run_kind, "status": status, "full_acceptance_passed": passed,
            "required": required, "observed": observed, "failures": failures}


# --------------------------------------------------------------------------- configuration

def _run_id(source_name: str, controller: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_source = "".join(c if c.isalnum() or c in "-_" else "_" for c in source_name)
    return f"{stamp}_{safe_source}_{controller}"


def _browser_connection_url(base_url: str, ws_port: int) -> str:
    parts = urlsplit(base_url)
    if parts.scheme not in {"http", "https"} or not parts.netloc or parts.query or parts.fragment:
        raise ValueError("browser base URL must be an HTTP(S) origin or index.html URL without query/fragment")
    path = parts.path.rstrip("/")
    if not path.endswith("index.html"):
        path = f"{path}/index.html"
    return urlunsplit((parts.scheme, parts.netloc, path, f"wsPort={int(ws_port)}", ""))


def _make_config(controller: str, output_dir: Path,
                 pid_settings_override: dict[str, float] | None = None) -> app.AppConfig:
    if controller not in CONTROLLERS:
        raise ValueError(f"unknown controller: {controller}")
    pid_document = json.loads(PID_SYNTHETIC_CONFIG.read_text(encoding="utf-8"))
    pid_settings = {key: value for key, value in pid_document.items()
                    if key in app.PID_CONTROLLER_DEFAULTS}
    if pid_settings_override:
        pid_settings.update(pid_settings_override)
    config = app.AppConfig(
        sample_rate=20_000,
        processing_block_ms=1000 * BLOCK_SAMPLES / 20_000,
        controller=controller,
        controller_config=PID_SYNTHETIC_CONFIG if controller == "pid" else None,
        controller_settings={"rule": app.controller_settings_for("rule"),
                             "pid": app.controller_settings_for("pid", pid_settings)},
        record_dir=output_dir,
        open_browser=False,
        ui_interval_s=0.1,
        safety=app.SafetyConfig(
            max_command_v=5.0, max_slew_v_per_s=2_000.0,
            max_abs_area_v_s=0.010, area_window_s=1.0,
            max_active_fraction=0.10, active_threshold_v=3.5,
            max_consecutive_active_s=0.050,
        ),
    )
    config.validate()
    return config


def _replay_blocks(replay: ReplayData, limit_samples: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    used = 0
    for first, values in replay.iter_chunks(BLOCK_SAMPLES):
        if limit_samples is not None and used >= limit_samples:
            break
        if limit_samples is not None:
            values = values[:, :max(0, min(values.shape[1], limit_samples - used))]
        if values.shape[1] == 0:
            break
        for offset in range(0, values.shape[1], BLOCK_SAMPLES):
            part = values[:, offset:offset + BLOCK_SAMPLES]
            padded = np.full((2, BLOCK_SAMPLES), np.nan, dtype=np.float64)
            padded[:, :part.shape[1]] = part
            yield first + offset, padded
            used += part.shape[1]


# --------------------------------------------------------------------------- harness parts

class _VirtualFinitePulseAo:
    """Unpaced stand-in for ``app.FinitePulseAo`` on the source sample clock.

    Same admission rules as the production worker: output must be armed for
    this generation, one pulse plays at a time, and onsets keep the configured
    minimum interval. Each admitted pulse is reserved and committed at once.
    """

    def __init__(self, config: app.AppConfig, state: app.RuntimeState,
                 publish: Callable[[app.PulseAoOutcome], None]) -> None:
        self.config, self.state, self.publish = config, state, publish
        self._busy_until = -1
        self._last_onset: int | None = None

    def service(self) -> None:
        """What the idle production worker does between pulses."""
        snapshot = self.state.snapshot()
        if snapshot.transition_pending and snapshot.fault is None:
            self.state.acknowledge_drain(snapshot.generation)
        if not snapshot.armed and snapshot.acquiring and snapshot.fault is None:
            self.state.mark_waveform_loaded(snapshot.waveform_key)

    def _outcome(self, plan: Any, controller: str, status: str, reason: str) -> None:
        self.publish(app.PulseAoOutcome(
            plan.pulse_id, plan.generation, plan.target_onset_sample_index,
            plan.target_onset_sample_index + plan.waveform_v.size, status, reason,
            plan.source_onset_sample_index, plan.target_onset_sample_index,
            plan.latest_sample_index, controller))

    def submit(self, plan: Any, **_timing: Any) -> None:
        snapshot = self.state.snapshot()
        onset = int(plan.source_onset_sample_index)
        allowed = (snapshot.running and snapshot.acquiring and snapshot.mode == "closed-loop"
                   and snapshot.armed and not snapshot.transition_pending
                   and snapshot.fault is None and snapshot.generation == plan.generation)
        if not allowed or onset < self._busy_until:
            self._outcome(plan, snapshot.controller, "cancelled", "finite AO busy or not armed")
            return
        minimum = round(snapshot.trigger_refractory_s * self.config.sample_rate)
        if self._last_onset is not None and onset - self._last_onset < minimum:
            self._outcome(plan, snapshot.controller, "cancelled", "finite AO minimum onset-to-onset interval")
            return
        self._outcome(plan, snapshot.controller, "reserved", "finite AO start pending")
        self._busy_until = onset + plan.waveform_v.size + 1  # pulse plus its trailing zero
        self._last_onset = onset
        self._outcome(plan, snapshot.controller, "committed", "virtual finite pulse on the source clock")

    def stop(self) -> None:
        return None


class _BrowserPresenceTracker:
    """Track real external UI WebSocket presence without claiming rendering."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ever_connected = self._connected = False
        self._disconnect_count = 0
        self._disconnected_ns = 0
        self._disconnected_since_ns: int | None = None

    def observe(self, connected: bool) -> None:
        now = time.perf_counter_ns()
        with self._lock:
            if connected and not self._connected:
                if self._disconnected_since_ns is not None:
                    self._disconnected_ns += now - self._disconnected_since_ns
                    self._disconnected_since_ns = None
                self._connected = self._ever_connected = True
            elif not connected and self._connected:
                self._connected = False
                self._disconnect_count += 1
                self._disconnected_since_ns = now

    def snapshot(self) -> dict[str, Any]:
        now = time.perf_counter_ns()
        with self._lock:
            open_ns = now - self._disconnected_since_ns if self._disconnected_since_ns is not None else 0
            return {"ever_connected": self._ever_connected, "disconnect_count": self._disconnect_count,
                    "disconnected_duration_ms": (self._disconnected_ns + open_ns) / 1e6,
                    "connected_at_finish": self._connected}


class _CountingUiHub(app.UiHub):
    """Counts packets; a second subscriber besides our own client is the browser."""

    def __init__(self, queue_size: int, browser: _BrowserPresenceTracker):
        super().__init__(queue_size)
        self.publish_count = 0
        self.last_packet: str | None = None
        self.browser = browser

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def subscribe(self) -> asyncio.Queue[str]:
        client = super().subscribe()
        self.browser.observe(self.client_count >= 2)
        return client

    def unsubscribe(self, client: asyncio.Queue[str]) -> None:
        super().unsubscribe(client)
        self.browser.observe(self.client_count >= 2)

    def publish(self, packet: str) -> None:
        self.publish_count += 1
        self.last_packet = packet
        super().publish(packet)


def _summary_ms(samples_ns: list[int]) -> dict[str, float | int]:
    values = np.asarray(samples_ns, dtype=np.float64) / 1e6
    return {"count": int(values.size), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values))}


class _Harness:
    """One benchmark case: real core, recorder, UI transport and finite pulse output."""

    RECORDER_BACKPRESSURE_FRACTION = 0.8

    def __init__(self, config: app.AppConfig, source_name: str, metadata: dict[str, Any], *,
                 progress_path: Path | None = None, progress_interval_s: float = 10.0,
                 paced: bool = False, simulation: bool = False,
                 on_pulse: Callable[[int], None] | None = None,
                 browser_ui: bool = False, external_browser: bool = False,
                 browser_base_url: str = "http://127.0.0.1:8000"):
        self.config, self.paced, self.on_pulse = config, paced, on_pulse
        self.progress_path, self.progress_interval_s = progress_path, progress_interval_s
        self.esn = app.EsnRuntime(config.model_artifact, config)
        self.state = app.RuntimeState(
            esn_ready=self.esn.ready, start_paused=False,
            electrode_labels=config.electrode_labels, analysis_channel_index=config.analysis_channel_index,
            pulse_threshold_std=config.pulse_threshold_std, pulse_window_sec=config.pulse_window_sec,
            controller=config.controller,
            controller_ready={"esn": self.esn.ready, "rule": True, "pid": True},
            controller_settings=config.controller_settings, finite_output=True,
        )
        self.telemetry = app.Telemetry()
        self.browser = _BrowserPresenceTracker()
        self.hub = _CountingUiHub(config.ui_queue_packets, self.browser)
        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(target=self.loop.run_forever, name="benchmark-ui-loop", daemon=True)
        self.loop_thread.start()
        self.recorder = app.H5Recorder(config, metadata)
        self.recording_path = self.recorder.start(_run_id(source_name, config.controller))
        self.state.set_recording(True)
        self.core = app.AsyncUiProcessingCore(config, self.state, self.esn, self.recorder,
                                              self.hub, self.loop, self.telemetry)
        self.ui_consumed_count = 0
        self.ui_server, self.ui_client, self.ui_consumer, self.ui_port = self._run_on_loop(
            self._start_ui_transport())
        self.metrics = RunMetrics(
            case_id=self.recording_path.stem, source_name=source_name, controller=config.controller,
            sample_rate_hz=config.sample_rate, block_samples=config.chunk_size,
            block_ms=config.processing_block_ms, deadline_ms=config.chunk_size * 1000 / config.sample_rate,
            paced=paced, simulation=simulation, browser_ui_required=bool(browser_ui),
        )
        self._pulse_lock = threading.Lock()
        self._submitted: set[str] = set()
        self._terminal: dict[str, str] = {}
        self._commit_ids: set[str] = set()
        self._seen_events: set[str] = set()
        self.scheduler: Any = (app.SimulatedFinitePulseAo(config, self.state, self._publish_outcome) if paced
                               else _VirtualFinitePulseAo(config, self.state, self._publish_outcome))
        if paced:
            self.scheduler.start()
        self.latencies_ns: list[int] = []
        self.thread_cpu_ns: list[int] = []
        self.lags_s: list[float] = []
        self.component_ns: dict[str, list[int]] = {}
        self._recent: list[dict[str, Any]] = []
        self._gc_pauses_ns: list[int] = []
        self._gc_started: dict[int, int] = {}
        gc.callbacks.append(self._gc_callback)
        self._instrument_core_components()
        self.state.set_output_settings(amplitude_v=0.5, duration_ms=config.trigger_duration_ms,
                                       polarity=config.trigger_polarity,
                                       refractory_s=config.trigger_refractory_s)
        self.state.set_mode("closed-loop")
        self.pacing_epoch: float | None = None
        self.started_at: float | None = None
        self.last_source_index: int | None = None
        self.last_progress = time.monotonic()
        self._closed = False
        if browser_ui:
            self._wait_for_browser(browser_base_url, external_browser)

    # ---- setup helpers
    def _run_on_loop(self, awaitable):
        return asyncio.run_coroutine_threadsafe(awaitable, self.loop).result(timeout=10.0)

    async def _start_ui_transport(self):
        self.ui_shutdown = asyncio.Event()
        server = await websockets.serve(
            lambda websocket: app.websocket_handler(
                websocket, self.state, self.recorder, self.hub, self.ui_shutdown, self.config),
            self.config.ws_host, 0)
        port = server.sockets[0].getsockname()[1]
        client = await websockets.connect(f"ws://{self.config.ws_host}:{port}")

        async def consume() -> None:
            async for packet in client:
                parse_ui_packet(packet)
                self.ui_consumed_count += 1

        return server, client, asyncio.create_task(consume()), port

    async def _stop_ui_transport(self) -> None:
        self.ui_shutdown.set()
        await self.ui_client.close()
        self.ui_server.close()
        await self.ui_server.wait_closed()
        self.ui_consumer.cancel()
        await asyncio.gather(self.ui_consumer, return_exceptions=True)

    def _wait_for_browser(self, base_url: str, external: bool) -> None:
        url = _browser_connection_url(base_url, self.ui_port)
        if external:
            write_progress(self.progress_path, {"type": "browser_required", "case_id": self.metrics.case_id,
                                                "ws_port": self.ui_port, "url": url})
        elif not app.webbrowser.open(url, new=1):
            self.abort()
            raise RuntimeError("could not open the controller UI browser")
        deadline = time.monotonic() + 120.0
        while self.hub.client_count < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        if not self.browser.snapshot()["ever_connected"]:
            self.abort()
            raise TimeoutError("browser UI did not connect to the benchmark WebSocket")

    def _gc_callback(self, phase: str, info: dict[str, Any]) -> None:
        key = threading.get_ident()
        if phase == "start":
            self._gc_started[key] = time.perf_counter_ns()
        elif (started := self._gc_started.pop(key, None)) is not None:
            self._gc_pauses_ns.append(time.perf_counter_ns() - started)

    def _instrument(self, owner: Any, method_name: str, metric: str) -> None:
        method = getattr(owner, method_name, None)
        if method is None:
            return
        samples = self.component_ns.setdefault(metric, [])

        def timed(*args, **kwargs):
            started = time.perf_counter_ns()
            try:
                return method(*args, **kwargs)
            finally:
                samples.append(time.perf_counter_ns() - started)

        setattr(owner, method_name, timed)

    def _instrument_core_components(self) -> None:
        # Nested timings are diagnostic and stay inside each measured process call.
        self._instrument(self.core.safety, "process", "safety_process")
        self._instrument(self.core.actuator, "process", "actuator_process")
        self._instrument(self.recorder, "submit", "recorder_submit")
        self._instrument(self.core, "_publish_ui", "ui_submission")
        self._instrument(self.esn, "diagnostics", "esn_diagnostics")
        for name, controller in self.core.controllers.items():
            self._instrument(controller, "step", f"controller_{name}_step")
            envelope = getattr(controller, "envelope", None)
            if envelope is not None:
                self._instrument(envelope, "process", f"feature_{name}_envelope")

    # ---- pulses
    def _submit_pulse(self, plan: Any) -> None:
        with self._pulse_lock:
            self._submitted.add(plan.pulse_id)
        self.scheduler.submit(plan)

    def _publish_outcome(self, outcome: app.PulseAoOutcome) -> None:
        with self._pulse_lock:
            if outcome.status in PULSE_TERMINAL:
                self._terminal.setdefault(outcome.pulse_id, outcome.status)
            if outcome.status == "committed" and outcome.pulse_id not in self._commit_ids:
                self._commit_ids.add(outcome.pulse_id)
                self.metrics.pulse_commit_samples += outcome.end_sample_index - outcome.start_sample_index
                if self.on_pulse is not None:
                    self.on_pulse(int(outcome.source_onset_sample_index))
        self.core.enqueue_ao_outcome(outcome)

    def _record_pulse_events(self) -> None:
        for event in self.core.last_pulse_events:
            pulse_id = str(event.pulse_id)
            if pulse_id in self._seen_events:
                continue
            self._seen_events.add(pulse_id)
            self.metrics.requested_pulse_events += 1
            self.metrics.pulse_request_ids.append(pulse_id)
            status = str(event.status)
            if status.startswith("rejected"):
                self.metrics.rejected_pulse_events += 1
                self.metrics.pulse_rejected_ids.append(pulse_id)
            elif status in {"rendered_for_ao", "committed_tail_rendered"}:
                self.metrics.rendered_pulse_events += 1
            else:
                self.metrics.unclassified_pulse_events += 1
                self.metrics.notes.append(f"unclassified pulse event {pulse_id}: {status}")

    # ---- per block
    def _wait_for_recorder(self) -> None:
        """Unpaced only: let the bounded HDF5 queue drain between blocks, outside timing."""
        threshold = max(1, math.floor(self.config.logger_queue_blocks * self.RECORDER_BACKPRESSURE_FRACTION))
        if self.recorder.backlog < threshold:
            return
        started = time.perf_counter()
        self.metrics.recorder_backpressure_wait_count += 1
        try:
            while self.recorder.backlog >= threshold // 2 and not self.recorder.error:
                if time.perf_counter() - started > 30.0:
                    raise TimeoutError(
                        f"HDF5 writer made no progress for 30 s during an unpaced run: "
                        f"queue_depth={self.recorder.backlog}, "
                        f"queue_capacity_blocks={self.config.logger_queue_blocks}, "
                        f"threshold_blocks={threshold}")
                time.sleep(0.001)
        finally:
            self.metrics.recorder_backpressure_wait_ms += (time.perf_counter() - started) * 1000

    def process(self, source_index: int, values_mv: np.ndarray, roles: tuple[str, str],
                labels: tuple[str, str], analysis_channel_index: int, *, stim_enabled: bool = True) -> None:
        if values_mv.shape != (2, self.config.chunk_size):
            raise ValueError(f"processing input shape must be (2, {self.config.chunk_size})")
        if self.last_source_index is not None:
            if source_index <= self.last_source_index:
                raise ValueError("replay source sample indices must increase monotonically")
            self.metrics.source_index_gap_samples += max(
                0, source_index - self.last_source_index - self.config.chunk_size)
        self.last_source_index = source_index
        if self.started_at is None:
            self.started_at = time.perf_counter()
        period = self.config.chunk_size / self.config.sample_rate
        if self.paced:
            # A block becomes available when its last sample has been acquired.
            if self.pacing_epoch is None:
                self.pacing_epoch = time.perf_counter()
            available = self.pacing_epoch + (self.metrics.processed_blocks + 1) * period
            remaining = available - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            self.lags_s.append(max(0.0, time.perf_counter() - available))
        else:
            self.scheduler.service()
            self._wait_for_recorder()
        started_ns = time.perf_counter_ns()
        cpu_started = time.thread_time_ns()
        _, _, esn_ms, _ = self.core.process(
            values_mv, sample_index=source_index,
            input_is_electrode_mV=True, input_roles=roles, input_labels=labels,
            input_analysis_channel_index=analysis_channel_index,
            submit_pulse=self._submit_pulse,
        )
        elapsed_ns = time.perf_counter_ns() - started_ns
        self.thread_cpu_ns.append(time.thread_time_ns() - cpu_started)
        self.latencies_ns.append(elapsed_ns)
        elapsed_ms = elapsed_ns / 1e6
        self._recent.append({"source_sample_index": source_index, "wall_ms": elapsed_ms,
                             "recorder_backlog": self.recorder.backlog})
        del self._recent[:-FAULT_CONTEXT_BLOCKS]
        metrics = self.metrics
        metrics.processed_blocks += 1
        metrics.source_samples += int(np.count_nonzero(np.isfinite(values_mv[0])))
        metrics.deadline_exceeded_blocks += int(elapsed_ms > metrics.deadline_ms)
        diagnostics = self.core._last_diagnostics
        metrics.last_controller_ready = bool(diagnostics.get("ready", False))
        metrics.last_controller_calibrated = bool(diagnostics.get("calibrated", False))
        z_score = diagnostics.get("z_score")
        metrics.last_controller_z_score = (float(z_score) if z_score is not None and np.isfinite(z_score)
                                           else None)
        metrics.last_controller_reason = str(diagnostics.get("reason", ""))
        rate = float(diagnostics.get("requested_rate_hz", 0) or 0)
        metrics.requested_rate_blocks += int(rate > 0)
        metrics.max_requested_rate_hz = max(metrics.max_requested_rate_hz, rate)
        self._record_pulse_events()
        self.telemetry.update_block(sample_index=self.core.sample_index, ai_ms=0.0, esn_ms=esn_ms, ao_ms=0.0,
                                    block_ms=elapsed_ms, deadline_ms=metrics.deadline_ms,
                                    logger_backlog=self.recorder.backlog)
        snapshot = self.state.snapshot()
        if stim_enabled and not snapshot.armed and not snapshot.transition_pending and not snapshot.fault:
            try:
                self.state.set_armed(True)
            except ValueError:
                pass  # calibration or waveform load still pending
        elif not stim_enabled and snapshot.armed:
            self.state.set_armed(False)
        if time.monotonic() - self.last_progress >= self.progress_interval_s:
            self.last_progress = time.monotonic()
            write_progress(self.progress_path, {
                "type": "run_progress", "case_id": metrics.case_id, "controller": self.config.controller,
                "processed_blocks": metrics.processed_blocks,
                "elapsed_source_seconds": metrics.source_samples / self.config.sample_rate,
                "last_lag_ms": self.lags_s[-1] * 1000 if self.lags_s else None,
                "recorder_backlog": self.recorder.backlog, "pulses_committed": len(self._commit_ids),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            })

    # ---- end of case
    def _stop_runtime(self) -> None:
        """Run every shutdown step even if an earlier one fails; raise the first failure."""
        if self._closed:
            return
        self._closed = True
        if self.started_at is not None:
            self.metrics.run_wall_s = time.perf_counter() - self.started_at
        errors: list[BaseException] = []

        def step(action: Callable[[], Any]) -> None:
            try:
                action()
            except Exception as exc:
                errors.append(exc)
                self.metrics.notes.append(f"cleanup failed: {type(exc).__name__}: {exc}")

        step(lambda: self.state.set_armed(False))
        step(self._settle_output)
        step(self.scheduler.stop)
        step(self.core.drain_ao_notifications)
        step(lambda: self.state.set_recording(False))
        step(self.recorder.stop_recording)
        step(self.recorder.close)
        step(self._flush_ui)
        step(self.core.close_ui)
        step(lambda: self._run_on_loop(self._stop_ui_transport()))
        step(lambda: self.loop.call_soon_threadsafe(self.loop.stop))
        step(lambda: self.loop_thread.join(timeout=3))
        step(self.loop.close)
        if self._gc_callback in gc.callbacks:
            gc.callbacks.remove(self._gc_callback)
        if errors:
            raise errors[0]

    def _settle_output(self) -> None:
        if self.paced:
            # Let a pulse that is still playing finish and the worker acknowledge the disarm drain.
            deadline = time.monotonic() + 2.0
            while self.state.snapshot().transition_pending and time.monotonic() < deadline:
                time.sleep(0.005)
        else:
            self.scheduler.service()

    def _flush_ui(self) -> None:
        # Short unpaced runs can end before the UI worker serializes its queued packet
        # and before the client reads it; close_ui would drop that packet.
        deadline = time.monotonic() + 2.0
        while not self.core._ui_jobs.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
        while self.ui_consumed_count < self.hub.publish_count and time.monotonic() < deadline:
            time.sleep(0.01)

    def finish(self) -> RunMetrics:
        self._stop_runtime()
        metrics = self.metrics
        metrics.runtime_fault = self.state.snapshot().fault
        if metrics.runtime_fault:
            metrics.fault_context = list(self._recent)
        with self._pulse_lock:
            statuses = list(self._terminal.values())
            metrics.ao_pulses_submitted = len(self._submitted)
            metrics.ao_pulses_committed = statuses.count("committed")
            metrics.ao_pulses_cancelled = statuses.count("cancelled")
            metrics.ao_pulses_write_unknown = statuses.count("write_unknown")
            metrics.ao_pulses_unresolved = len(self._submitted - set(self._terminal))
            metrics.pulse_commit_ids = sorted(self._commit_ids)
        metrics.actuator_rate_phase_reset_count = int(self.core.actuator.rate_phase_reset_count)
        metrics.ui_packets_submitted = self.hub.publish_count
        metrics.ui_packets_consumed = self.ui_consumed_count
        metrics.recorder_max_backlog = self.telemetry.snapshot()["logger_high_water"]
        browser = self.browser.snapshot()
        metrics.browser_connected = bool(browser["ever_connected"])
        metrics.browser_disconnect_count = int(browser["disconnect_count"])
        metrics.browser_disconnected_duration_ms = float(browser["disconnected_duration_ms"])
        metrics.browser_connected_at_finish = bool(browser["connected_at_finish"])
        try:
            with h5py.File(self.recording_path, "r") as recording:
                metrics.recording_completed = int(recording.attrs.get("complete", 0)) == 1
                metrics.recording_committed_samples = int(recording.attrs.get("committed_samples", 0))
        except (OSError, KeyError, TypeError, ValueError):
            metrics.recording_completed = False
        metrics.duration_source_s = metrics.source_samples / self.config.sample_rate
        if self.latencies_ns:
            timing = _summary_ms(self.latencies_ns)
            metrics.process_median_ms, metrics.process_p95_ms = timing["median"], timing["p95"]
            metrics.process_p99_ms, metrics.process_max_ms = timing["p99"], timing["max"]
            cpu = _summary_ms(self.thread_cpu_ns)
            metrics.process_thread_cpu_median_ms = cpu["median"]
            metrics.process_thread_cpu_p95_ms, metrics.process_thread_cpu_max_ms = cpu["p95"], cpu["max"]
        if self.lags_s:
            lags = np.asarray(self.lags_s) * 1000
            metrics.source_availability_lag_median_ms = float(np.median(lags))
            metrics.source_availability_lag_p95_ms = float(np.percentile(lags, 95))
            metrics.source_availability_lag_max_ms = float(np.max(lags))
        metrics.gc_pause_count = len(self._gc_pauses_ns)
        metrics.gc_pause_max_ms = max(self._gc_pauses_ns, default=0) / 1e6
        metrics.component_timings_ms = {name: _summary_ms(samples)
                                        for name, samples in self.component_ns.items() if samples}
        write_progress(self.progress_path, {
            "type": "run_complete", "case_id": metrics.case_id, "processed_blocks": metrics.processed_blocks,
            "pulses_committed": metrics.ao_pulses_committed, "runtime_fault": metrics.runtime_fault,
            "completed_at_utc": datetime.now(timezone.utc).isoformat()})
        return metrics

    def abort(self) -> None:
        try:
            self._stop_runtime()
        except Exception:  # cleanup after a primary failure must not hide it; notes record it
            pass


# --------------------------------------------------------------------------- replay cases

def run_replay_case(replay_path: Path, controller: str, *, limit_seconds: float | None = None,
                    paced: bool = False, progress_path: Path | None = None,
                    progress_interval_s: float = 10.0, recording_dir: Path | None = None,
                    browser_ui: bool = False, external_browser: bool = False,
                    browser_base_url: str = "http://127.0.0.1:8000",
                    expected_source_samples: int | None = None) -> tuple[RunMetrics, dict[str, Any]]:
    replay_path = replay_path.resolve()
    if not replay_path.is_file():
        raise FileNotFoundError(
            f"replay file not found: {replay_path}. Import the canonical ABF files into "
            "recordings/ca3_slow_waves; see docs/replay_import.md, or pass an existing file with --trace.")
    replay = load_replay(replay_path)
    if replay.sample_rate_hz != 20_000:
        raise ValueError("benchmark trace must be 20 kHz")
    if expected_source_samples is not None and replay.sample_count != expected_source_samples:
        raise ValueError(f"{replay_path} has {replay.sample_count} samples; expected {expected_source_samples}")
    if paced and limit_seconds is not None and limit_seconds > replay.duration_seconds:
        raise ValueError(f"paced run requested {limit_seconds:g}s but finite source ends at "
                         f"{replay.duration_seconds:g}s")
    with tempfile.TemporaryDirectory(prefix="echo-chamber-benchmark-") as tmp:
        record_dir = recording_dir or Path(tmp)
        record_dir.mkdir(parents=True, exist_ok=True)
        config = replace(_make_config(controller, record_dir), electrode_labels=replay.channel_labels,
                         analysis_channel_index=replay.analysis_channel_index)
        source = {
            "path": str(replay_path), "sha256": file_sha256(replay_path),
            "sample_count": replay.sample_count, "sample_rate_hz": replay.sample_rate_hz,
            "duration_seconds": replay.duration_seconds, "labels": replay.channel_labels,
            "roles": replay.channel_roles, "analysis_channel_index": replay.analysis_channel_index,
            "segments": [asdict(s) for s in replay.segments], "metadata": replay.metadata,
        }
        metadata = {"application": "Echo Chamber controller benchmark", "source": source,
                    "configuration": app.serializable_config(config),
                    "git_revision": git_revision(), "physical_pulse_claims": False}
        harness = _Harness(config, replay_path.stem, metadata, progress_path=progress_path,
                           progress_interval_s=progress_interval_s, paced=paced, browser_ui=browser_ui,
                           external_browser=external_browser, browser_base_url=browser_base_url)
        limit = int(round(limit_seconds * replay.sample_rate_hz)) if limit_seconds is not None else None
        try:
            for source_index, values in _replay_blocks(replay, limit):
                harness.process(source_index, values, replay.channel_roles, replay.channel_labels,
                                replay.analysis_channel_index)
            metrics = harness.finish()
        except BaseException:
            harness.abort()
            raise
        environment = {
            "python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "git_revision": git_revision(),
            "source_path": str(replay_path), "source_sha256": source["sha256"],
            "config": app.serializable_config(config),
            "recording_file": str(harness.recording_path),
            "recording_file_retained": recording_dir is not None,
            "ao_output": "production FinitePulseAo worker, NI simulated" if paced
                         else "virtual finite pulses on the source clock",
            "core_telemetry": harness.telemetry.snapshot(),
            "physical_pulse_claims": False,
        }
    return metrics, environment


# --------------------------------------------------------------------------- output files

COVERAGE_CSV_KEYS = {"duration_seconds": "duration_seconds", "blocks": "processed_blocks",
                     "samples": "source_samples", "sample_rate_hz": "sample_rate_hz",
                     "block_samples": "block_samples", "block_ms": "block_ms", "deadline_ms": "deadline_ms"}
ACCEPTANCE_CSV_FIELDS = (
    "case_status", "failure_type", "failure_message", "acceptance_scope", "runtime_checks_passed",
    "runtime_failures", "full_acceptance_status", "full_acceptance_passed",
    *(f"{side}_{name}" for side in ("required", "observed") for name in COVERAGE_CSV_KEYS),
    "coverage_complete", "collection_status", "collection_full_acceptance_passed",
    "collection_failures", "matrix_complete",
)


def _csv_row(metrics: RunMetrics | None, failure: dict[str, Any] | None,
             acceptance: dict[str, Any] | None, collection: dict[str, Any] | None) -> dict[str, Any]:
    names = [item.name for item in fields(RunMetrics)]
    row: dict[str, Any] = {name: "" for name in names}
    if metrics is not None:
        row.update({key: (json.dumps(json_safe(value)) if isinstance(value, (list, dict)) else value)
                    for key, value in asdict(metrics).items()})
    if failure is not None:
        row.update({k: failure[k] for k in ("case_id", "source_name", "controller") if k in failure})
    row["case_status"] = "completed" if metrics is not None else "failed"
    row["failure_type"] = failure.get("exception_type", "Exception") if failure else ""
    row["failure_message"] = failure.get("message", "") if failure else ""
    if acceptance is not None:
        row.update({
            "acceptance_scope": acceptance.get("scope", ""),
            "runtime_checks_passed": acceptance.get("runtime_checks_passed"),
            "runtime_failures": json.dumps(acceptance.get("runtime_failures", [])),
            "full_acceptance_status": acceptance.get("full_acceptance_status", ""),
            "full_acceptance_passed": acceptance.get("full_acceptance_passed"),
            "coverage_complete": (acceptance.get("coverage") or {}).get("complete"),
        })
        coverage = acceptance.get("coverage") or {}
        for side in ("required", "observed"):
            values = coverage.get(side) or {}
            for name, key in COVERAGE_CSV_KEYS.items():
                row[f"{side}_{name}"] = values.get(key, "")
    if collection is not None:
        row.update({"collection_status": collection.get("status", ""),
                    "collection_full_acceptance_passed": collection.get("full_acceptance_passed"),
                    "collection_failures": json.dumps(collection.get("failures", []))})
    return row


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    names = [item.name for item in fields(RunMetrics)] + list(ACCEPTANCE_CSV_FIELDS)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _document_header(schema: str) -> dict[str, Any]:
    return {"schema": schema, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_revision": git_revision(), "python": platform.python_version(),
            "machine": platform.platform(), "processor": platform.processor(),
            "ao_output": "finite pulses", "physical_pulse_claims": False}


def write_results(metrics: list[RunMetrics], environments: list[dict[str, Any]], output_dir: Path, *,
                  run_kind: str, acceptance: list[dict[str, Any]] | None = None,
                  case_failures: list[dict[str, Any]] | None = None,
                  collection_acceptance: dict[str, Any] | None = None) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = output_dir / f"controller_{run_kind}_{stamp}.json"
    document = {**_document_header("echo-chamber-controller-benchmark-v2"),
                "reference": dict(REFERENCE_COVERAGE),
                "acceptance": acceptance or [], "collection_acceptance": collection_acceptance,
                "cases": [asdict(x) for x in metrics], "environments": environments,
                "case_failures": case_failures or []}
    json_path.write_text(json.dumps(json_safe(document), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    by_id = {item["case_id"]: item for item in acceptance or []}
    rows = [_csv_row(item, None, by_id.get(item.case_id), collection_acceptance) for item in metrics]
    rows += [_csv_row(None, failure, by_id.get(str(failure.get("case_id"))), collection_acceptance)
             for failure in case_failures or []]
    csv_path = json_path.with_suffix(".csv")
    _write_csv(csv_path, rows)
    return json_path, csv_path


def write_case_checkpoint(output_dir: Path, *, run_kind: str, case_index: int,
                          metrics: RunMetrics | None = None, environment: dict[str, Any] | None = None,
                          failure: dict[str, Any] | None = None, requested_scope: str | None = None,
                          collection_progress: dict[str, Any] | None = None) -> tuple[Path, Path]:
    """Persist one case immediately; the checkpoint never marks a matrix complete."""
    if (metrics is None) == (failure is None):
        raise ValueError("provide exactly one of metrics or failure")
    output_dir.mkdir(parents=True, exist_ok=True)
    case_id = metrics.case_id if metrics is not None else str(failure.get("case_id", "unknown"))
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in case_id)
    json_path = output_dir / f"controller_case_{case_index:03d}_{safe_id}.json"
    acceptance = (evaluate_case_acceptance(metrics, run_kind, requested_scope) if metrics is not None
                  else failed_case_acceptance(case_id, failure or {}, requested_scope or "diagnostic_prefix"))
    document = {**_document_header("echo-chamber-controller-case-checkpoint-v2"),
                "run_kind": run_kind, "case_index": case_index,
                "case_status": "completed" if metrics is not None else "failed", "matrix_complete": False,
                "case": asdict(metrics) if metrics is not None else None, "environment": environment,
                "failure": failure, "acceptance": acceptance, "collection_progress": collection_progress}
    json_path.write_text(json.dumps(json_safe(document), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    csv_path = json_path.with_suffix(".csv")
    _write_csv(csv_path, [{**_csv_row(metrics, failure, acceptance, collection_progress),
                           "matrix_complete": False}])
    return json_path, csv_path
