"""Measure AO pulse delay from a loopback recording.

Wire AO0 into a spare AI channel and start Echo Chamber with
``--stim-monitor-ai <that channel>``. This script then times every output pulse
on the AI clock:

* input -> output: rising edge on the analysis input (signal generator) to the
  rising edge of the recorded output pulse. Works for current .h5 recordings
  and echoChamber_v4 .npyseq recordings, so the two can be compared directly.
* decision -> output (.h5 only): the AI sample at which the controller fired,
  and the newest AI sample the app had seen at that moment, to the output edge.
* host stages (with --log): per-pulse timings from the "AO timing" run-log lines.

Example:
    python tools/ao_latency.py recordings/20261201_101500_test.h5 --log recordings/..._run.log
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def load(path: Path, monitor_source: str):
    """Return (inputs (2, N), monitor (N,), recorded AO command (N,) or None, rate, stage rows or None)."""
    if path.suffix == ".h5":
        import h5py
        with h5py.File(path, "r") as f:
            ai = f["signals/ai_raw_V"][:]
            if monitor_source == "auto":
                if "actual_stim_monitor_V" not in f["signals"]:
                    raise SystemExit("No actual_stim_monitor_V: record with --stim-monitor-ai <channel>, "
                                     "or pass --monitor ai1 if AO0 is looped into input 2.")
                monitor = f["signals/actual_stim_monitor_V"][0]
            else:
                monitor = ai[int(monitor_source[-1])]
            command = f["signals/ao_command_V"][0] if "ao_command_V" in f["signals"] else None
            rate = float(f.attrs.get("sample_rate_hz", 20000))
            stages = f["events/action_stages"][:] if "events" in f and "action_stages" in f["events"] else None
            # Event rows count samples from acquisition start; the signal arrays start at this one.
            first = int(f.attrs.get("first_ai_sample_index", 0))
            log_name = json.loads(f.attrs["metadata_json"]).get("run_log") if "metadata_json" in f.attrs else None
        if stages is not None:
            for field in ("source_sample_index", "latest_sample_index"):
                stages[field] -= np.uint64(first)
        log = path.with_name(log_name) if log_name else None
        return ai, monitor, command, rate, stages, (log if log and log.exists() else None)
    if path.suffix == ".npyseq":  # echoChamber_v4
        meta = json.loads(path.with_suffix(".json").read_text())
        rows = meta["rows"]
        if monitor_source == "auto" and "actual_stim_monitor_V" not in rows:
            raise SystemExit("No actual_stim_monitor_V row: record with --stim-monitor-ai <channel>.")
        blocks = []
        with path.open("rb") as f:
            while True:
                try:
                    blocks.append(np.load(f, allow_pickle=False))
                except (EOFError, ValueError):
                    break
        data = np.hstack(blocks)
        config = meta.get("configuration", {})
        rate = float(config.get("sample_rate", config.get("sample_rate_hz", 20000)))
        monitor = (data[rows.index("actual_stim_monitor_V")] if monitor_source == "auto"
                   else data[2 + int(monitor_source[-1])])
        return data[2:4], monitor, data[rows.index("safe_ao_command_V")], rate, None, None
    raise SystemExit(f"Unsupported file type: {path.suffix}")


def rising_edges(x: np.ndarray, min_swing: float) -> np.ndarray:
    """Sample indices where x first crosses halfway between its low and high levels."""
    # The top uses the maximum: a few short pulses in a long run sit far below any high percentile.
    lo, hi = np.percentile(x, 1), float(np.max(x)) if x.size else 0.0
    if hi - lo < min_swing:
        return np.array([], dtype=np.int64)
    above = x > (lo + hi) / 2
    return np.flatnonzero(above[1:] & ~above[:-1]) + 1


def next_edge(edges: np.ndarray, at: np.ndarray, window: int):
    """First edge at or after each position, and whether it falls within window samples."""
    k = np.searchsorted(edges, at)
    found = edges[np.minimum(k, edges.size - 1)] if edges.size else np.zeros_like(at)
    return found, (k < edges.size) & (found - at <= window)


def summary(name: str, values_ms) -> None:
    v = np.asarray(values_ms, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        print(f"  {name:<34} no data")
        return
    print(f"  {name:<34} n={v.size:<5} median={np.median(v):7.2f}  p5={np.percentile(v, 5):7.2f}"
          f"  p95={np.percentile(v, 95):7.2f}  max={v.max():7.2f} ms")


def host_stages(log: Path, rate: float) -> None:
    keys = ("ai_received_ns", "processing_started_ns", "submitted_ns", "worker_picked_ns",
            "ni_start_begin_ns", "ni_start_end_ns")
    rows = []
    for line in log.read_text(errors="replace").splitlines():
        if "AO timing" not in line:
            continue
        fields = dict(re.findall(r"(\w+)=(\S+)", line))
        if fields.get("status") != "committed":
            continue
        try:
            times = [int(fields[k]) for k in keys]
        except (KeyError, ValueError):
            continue
        unread = fields.get("ai_unread_samples", "None")  # only logged with --measure-ai-backlog
        rows.append(times + [int(unread) if unread.isdigit() else np.nan])
    if not rows:
        print("  no committed 'AO timing' lines in the log")
        return
    r = np.asarray(rows, dtype=np.float64)
    summary("AI data already queued at read", r[:, 6] / rate * 1000)
    labels = ("AI read -> processing start", "processing -> pulse submitted",
              "submitted -> AO worker picked", "worker picked -> NI start call",
              "NI start call duration")
    for i, label in enumerate(labels):
        summary(label, (r[:, i + 1] - r[:, i]) / 1e6)
    summary("AI read -> NI start returned", (r[:, 5] - r[:, 0]) / 1e6)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording", type=Path, help=".h5 (current) or .npyseq (echoChamber_v4)")
    p.add_argument("--input", type=int, default=0, choices=(0, 1), help="input carrying the generator pulses")
    p.add_argument("--monitor", default="auto", choices=("auto", "ai0", "ai1"),
                   help="where the looped-back AO pulse is: the --stim-monitor-ai dataset (auto) or an input")
    p.add_argument("--log", type=Path, help="*_run.log for host-side stage timings (default: the one the .h5 names)")
    p.add_argument("--window-ms", type=float, default=500.0, help="max input-to-output gap to pair edges")
    a = p.parse_args()

    ai, monitor, command, rate, stages, found_log = load(a.recording, a.monitor)
    a.log = a.log or found_log
    to_ms = 1000.0 / rate
    out_edges = rising_edges(monitor, min_swing=0.5)
    in_edges = rising_edges(ai[a.input], min_swing=0.01)
    print(f"{a.recording.name}: {monitor.size / rate:.1f} s at {rate:.0f} Hz, "
          f"{in_edges.size} input pulses, {out_edges.size} output pulses on the monitor")

    window = int(a.window_ms / to_ms)
    pos = np.searchsorted(in_edges, out_edges, side="right") - 1
    paired = (pos >= 0) & (out_edges - in_edges[np.maximum(pos, 0)] <= window)
    print("\nOn the AI clock (physical):")
    summary("input edge -> output edge", (out_edges[paired] - in_edges[pos[paired]]) * to_ms)
    _, answered = next_edge(out_edges, in_edges, window)
    print(f"  input pulses with no output within {a.window_ms:.0f} ms: {int((~answered).sum())}")
    if command is not None:
        # The app writes each pulse into ao_command_V at the sample it intended; the gap to the
        # physical edge is how far the recorded command sits ahead of the real output.
        cmd_edges = rising_edges(command, min_swing=0.5)
        edge, hit = next_edge(out_edges, cmd_edges, window)
        print(f"  recorded AO command pulses: {cmd_edges.size}")
        summary("recorded command -> output edge", (edge[hit] - cmd_edges[hit]) * to_ms)

    if stages is not None and stages.size:
        commits = stages[stages["stage"] == b"ao_commit"]
        source = commits["source_sample_index"].astype(np.int64)
        latest = commits["latest_sample_index"].astype(np.int64)
        edge, ok = next_edge(out_edges, source, window)
        print(f"\nPer pulse ({commits.size} committed in the recording, {int(ok.sum())} matched to an edge):")
        summary("decision sample -> output edge", (edge[ok] - source[ok]) * to_ms)
        summary("newest sample seen -> output edge", (edge[ok] - latest[ok]) * to_ms)
        other = {s.decode(): int((stages["stage"] == s).sum()) for s in np.unique(stages["stage"])}
        print(f"  stage counts: {other}")

    if a.log:
        print("\nHost side (wall clock, from the run log):")
        host_stages(a.log, rate)


if __name__ == "__main__":
    main()
