"""Load and plot Echo Chamber HDF5 v6 recordings with armed-controller tags."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from readEchoChamberData import (
    Recording,
    display_indices,
    load_hdf5_v3_recording,
    required_display_rows,
    resolve_recording,
    select_time_window,
)


FORMAT_TAG = "echoChamber_H5_v6"


@dataclass(frozen=True)
class ArmedControllerEvent:
    sample_offset: int
    config_generation: int
    controller_id: str
    settings: dict[str, Any]


@dataclass(frozen=True)
class MultiControllerRecording:
    recording: Recording
    armed_events: tuple[ArmedControllerEvent, ...]


def _text(value: Any) -> str:
    return value.decode("utf-8").rstrip("\x00") if isinstance(value, bytes) else str(value)


def load_recording(path: Path) -> MultiControllerRecording:
    data_path = resolve_recording(path)
    with h5py.File(data_path, "r") as source:
        if source.attrs.get("schema") != "echo-chamber-recording":
            raise ValueError(f"not an Echo Chamber HDF5 recording: {data_path}")
        tag = _text(source.attrs.get("format_tag", ""))
        if tag != FORMAT_TAG:
            raise ValueError(f"expected {FORMAT_TAG}, got {tag or 'an untagged file'}")
        dataset = source.get("events/armed_controller_configs")
        if dataset is None:
            raise ValueError("HDF5 v6 file is missing events/armed_controller_configs")
        events: list[ArmedControllerEvent] = []
        for row in dataset[:]:
            raw_settings = _text(row["settings_json"])
            settings = json.loads(raw_settings) if raw_settings else {}
            events.append(ArmedControllerEvent(
                int(row["sample_offset"]), int(row["config_generation"]),
                _text(row["controller_id"]), settings,
            ))
    base = load_hdf5_v3_recording(data_path)
    return MultiControllerRecording(base, tuple(events))


def controller_tag(event: ArmedControllerEvent) -> str:
    settings = event.settings
    controller = event.controller_id.upper()
    values = settings.get("controller_settings", {})
    if event.controller_id == "rule":
        detail = f"lower={values.get('lower_z', '?')}, upper={values.get('upper_z', '?')} SD"
    elif event.controller_id == "pid":
        detail = (f"Kp={values.get('kp', '?')}, Ki={values.get('ki', '?')}, "
                  f"Kd={values.get('kd', '?')}, target={values.get('target_z', '?')}")
    elif event.controller_id == "esn":
        detection = settings.get("pulse_detection", {})
        detail = (f"threshold={detection.get('threshold_std', '?')} SD, "
                  f"window={detection.get('baseline_window_s', '?')} s")
    else:
        detail = ""
    trigger = settings.get("trigger", {})
    trigger_text = (f"trigger={trigger.get('level_V', '?')} V × "
                    f"{trigger.get('duration_ms', '?')} ms")
    return f"{controller}\n{detail}\n{trigger_text}" if detail else f"{controller}\n{trigger_text}"


def plot_recording(
    loaded: MultiControllerRecording,
    *,
    start: float = 0.0,
    duration: float | None = None,
    max_points: int = 200_000,
    save: Path | None = None,
    show: bool = True,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("plotting requires matplotlib; install requirements.txt") from exc

    recording = loaded.recording
    time, window = select_time_window(recording, start, duration)
    indices = display_indices(time.size, max_points)
    plot_time = time[indices]
    plot_data = window[:, indices]
    ca3, cortex, mode_row, ao_row = required_display_rows(
        recording.rows, recording.metadata.get("channel_roles", ()),
        recording.metadata.get("channel_labels", ()),
        recording.metadata.get("channel_regions", ()),
    )
    figure, axes = plt.subplots(4, 1, sharex=True, figsize=(15, 10), squeeze=False)
    axes_1d = axes[:, 0]

    for axis, role, (row_index, unit), region in zip(
        axes_1d[:2], ("CA3", "Cortex"), (ca3[0], cortex[0]), (ca3[1], cortex[1])
    ):
        axis.plot(plot_time, plot_data[row_index], linewidth=0.8)
        axis.set_title(f"{region} ({role})" if region != role else role,
                       loc="left", fontsize=10, fontweight="bold")
        axis.set_ylabel(unit)
        axis.grid(True, alpha=0.25)

    mode_axis = axes_1d[2]
    mode_axis.step(plot_time, plot_data[mode_row], where="post", color="black", linewidth=1)
    mode_axis.set_title("Mode and armed controller", loc="left", fontsize=10, fontweight="bold")
    mode_axis.set_ylim(-0.2, 1.55)
    mode_axis.set_yticks([0, 1], labels=["open", "closed / armed"])
    mode_axis.grid(True, alpha=0.25)

    first_sample = recording.data[recording.rows.index("ai_sample_index"), 0]
    recording_end = recording.time_seconds[-1]
    colors = {"rule": "#f59e0b", "pid": "#10b981", "esn": "#8b5cf6"}
    mode_values = recording.data[mode_row]
    for event in loaded.armed_events:
        event_time = (event.sample_offset + recording.data[0, 0] - first_sample) / recording.sample_rate
        if event_time < start or event_time > (start + duration if duration is not None else recording_end):
            continue
        following_open = np.flatnonzero(mode_values[event.sample_offset:] == 0)
        stop_offset = (event.sample_offset + int(following_open[0])
                       if following_open.size else mode_values.size - 1)
        stop_time = stop_offset / recording.sample_rate
        color = colors.get(event.controller_id, "#64748b")
        mode_axis.axvspan(event_time, stop_time, color=color, alpha=0.18)
        mode_axis.text(event_time, 1.08, controller_tag(event), color=color,
                       fontsize=7, va="bottom", ha="left")

    ao_delay = float(recording.metadata.get("ao_pipeline_delay_seconds", 0.0) or 0.0)
    axes_1d[3].plot(plot_time + ao_delay, plot_data[ao_row], linewidth=0.8)
    axes_1d[3].set_title("AO command", loc="left", fontsize=10, fontweight="bold")
    axes_1d[3].set_ylabel("V")
    axes_1d[3].grid(True, alpha=0.25)
    axes_1d[-1].set_xlabel("Time from recording start (s)")
    figure.suptitle(recording.data_path.name, fontsize=12)
    figure.tight_layout()

    if save is not None:
        destination = save.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=160, bbox_inches="tight")
        print(f"Saved plot: {destination}")
    if show:
        plt.show()
    else:
        plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--max-points", type=int, default=200_000)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--list-controllers", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        loaded = load_recording(args.recording)
        recording = loaded.recording
        print(f"Loaded {recording.data_path.name}: {recording.data.shape[1]:,} samples, "
              f"{len(loaded.armed_events)} armed interval(s)")
        if args.list_controllers:
            for event in loaded.armed_events:
                time_s = event.sample_offset / recording.sample_rate
                print(f"{time_s:10.3f} s  generation {event.config_generation}: "
                      f"{controller_tag(event).replace(chr(10), ' | ')}")
            return 0
        plot_recording(loaded, start=args.start, duration=args.duration,
                       max_points=args.max_points, save=args.save,
                       show=not args.no_show)
    except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
