"""Command-line interface for reproducible and headless Echo Chamber runs."""
from __future__ import annotations

import argparse
from pathlib import Path


def build_parser(*, base_dir: Path, default_mock_replay: Path, esn_artifact: Path,
                 passthrough_dc_block_hz: float, pulse_threshold_std: float,
                 pulse_window_sec: float, dry_test_allow_sustained_ao: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Echo Chamber compact HDF5 closed-loop LFP system")
    parser.add_argument("--mock", action="store_true",
                        help=f"replay the bundled sample recording ({default_mock_replay.relative_to(base_dir)})")
    parser.add_argument("--mock-replay", type=Path,
                        help="replay another Echo Chamber .h5 recording; implies --mock")
    parser.add_argument("--mock-overload-ms", type=float, default=0.0,
                        help="inject processing delay for overload tests")
    parser.add_argument("--device",
                        help="NI device name; the only connected device is selected automatically")
    parser.add_argument("--ai", nargs=2, default=("ai0", "ai1"),
                        metavar=("INPUT_1", "INPUT_2"))
    parser.add_argument("--ao", default="ao0")
    parser.add_argument("--hardware-profile", type=Path,
                        help="calibration/safety profile (real-hardware default: included pending-test profile)")
    parser.add_argument("--amplifier-gain", nargs=2, type=float,
                        metavar=("INPUT_1", "INPUT_2"),
                        help="override amplifier output gains; logged as pending test on real hardware")
    parser.add_argument("--ao-command-gain", type=float,
                        help="override NI AO volts per controller output unit; logged on real hardware")
    parser.add_argument("--stim-monitor-ai", help="optional AI channel measuring actual stimulus")
    parser.add_argument("--terminal-config", default="RSE", choices=("DIFFERENTIAL", "RSE", "NRSE"))
    parser.add_argument("--sample-rate", type=int, default=20_000)
    parser.add_argument("--processing-block-ms", type=float, default=5.0,
                        help="DAQ/controller processing interval in milliseconds")
    parser.add_argument("--ao-target-lead-ms", type=float, default=100.0,
                        help="desired queued AO duration; refill and batching are automatic")
    parser.add_argument("--passthrough-dc-block-hz", type=float, default=passthrough_dc_block_hz)
    parser.add_argument("--pulse-threshold-std", type=float, default=pulse_threshold_std)
    parser.add_argument("--pulse-window-sec", type=float, default=pulse_window_sec)
    parser.add_argument("--pulse-polarity", choices=("absolute", "positive", "negative"), default="absolute")
    parser.add_argument("--trigger-duration-ms", type=float, default=5.0)
    parser.add_argument("--trigger-polarity", choices=("active_high", "active_low"), default="active_high")
    parser.add_argument("--trigger-refractory-s", type=float, default=0.5)
    parser.add_argument("--model-artifact", type=Path, default=esn_artifact)
    parser.add_argument("--controller", choices=("none", "rule", "pid", "esn"), default="none")
    parser.add_argument("--controller-config", type=Path,
                        help="JSON settings for the selected rule or PID controller")
    parser.add_argument("--esn-backend", choices=("auto", "numpy", "numba"), default="auto")
    parser.add_argument("--max-command-v", type=float)
    parser.add_argument("--max-slew-v-per-s", type=float)
    parser.add_argument("--dry-test-allow-sustained-ao", action="store_true",
                        default=dry_test_allow_sustained_ao,
                        help="scope/dummy-load only: disable charge, duty-cycle, and continuous-output trips")
    parser.add_argument("--record-dir", type=Path, default=base_dir / "recordings")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--start-paused", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--run-seconds", type=float,
                        help="stop automatically; useful for soak tests")
    return parser

