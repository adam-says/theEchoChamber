"""Command-line interface for reproducible and headless Echo Chamber runs."""
from __future__ import annotations

import argparse
from pathlib import Path
from .defaults import ApplicationDefaults


def build_parser(*, defaults: ApplicationDefaults,
                 controller_choices: tuple[str, ...]) -> argparse.ArgumentParser:
    acquisition = defaults.document["acquisition"]
    esn = defaults.document["esn"]
    trigger = defaults.document["trigger"]
    interface = defaults.document["interface"]
    runtime = defaults.document["runtime"]
    parser = argparse.ArgumentParser(description="Echo Chamber compact HDF5 closed-loop LFP system")
    parser.add_argument("--mock", action="store_true",
                        help=f"replay the bundled sample recording ({defaults.value('paths', 'mock_replay')})")
    parser.add_argument("--mock-replay", type=Path,
                        help="replay another Echo Chamber .h5 recording; implies --mock")
    parser.add_argument("--mock-overload-ms", type=float, default=runtime["mock_overload_ms"],
                        help="inject processing delay for overload tests")
    parser.add_argument("--device", default=acquisition["device"],
                        help="override the configured NI device; without a preference, select a sole connected device automatically")
    parser.add_argument("--ai", nargs=2, default=tuple(acquisition["ai_channels"]),
                        metavar=("INPUT_1", "INPUT_2"))
    parser.add_argument("--ao", default=acquisition["ao_channel"])
    parser.add_argument("--hardware-profile", type=Path,
                        help="calibration/safety profile (real-hardware default: included pending-test profile)")
    parser.add_argument("--amplifier-gain", nargs=2, type=float,
                        metavar=("INPUT_1", "INPUT_2"),
                        help="override amplifier output gains; logged as pending test on real hardware")
    parser.add_argument("--ao-command-gain", type=float,
                        help="override NI AO volts per controller output unit; logged on real hardware")
    parser.add_argument("--stim-monitor-ai", help="optional AI channel measuring actual stimulus")
    parser.add_argument("--terminal-config", default=acquisition["terminal_configuration"], choices=("DIFFERENTIAL", "RSE", "NRSE"))
    parser.add_argument("--sample-rate", type=int, default=acquisition["sample_rate_hz"])
    parser.add_argument("--processing-block-ms", type=float, default=acquisition["processing_block_ms"],
                        help="DAQ/controller processing interval in milliseconds")
    parser.add_argument("--measure-ai-backlog", action="store_true",
                        help="bench only: sample the NI unread input count after each read")
    parser.add_argument("--bench-ao-edge", nargs=2, metavar=("PORT0_LINE", "PFI_INPUT"),
                        help="bench only: trigger preloaded AO via a jumper from e.g. port0/line0 to PFI0")
    parser.add_argument("--ao-target-lead-ms", type=float, default=defaults.value("clocked_mock", "ao_target_lead_ms"),
                        help="clocked mock output lead; not used by finite NI output")
    parser.add_argument("--passthrough-dc-block-hz", type=float, default=esn["passthrough_dc_block_hz"])
    parser.add_argument("--pulse-threshold-std", type=float, default=esn["pulse_threshold_std"])
    parser.add_argument("--pulse-window-sec", type=float, default=esn["pulse_window_sec"])
    parser.add_argument("--pulse-polarity", choices=("absolute", "positive", "negative"), default=esn["pulse_polarity"])
    parser.add_argument("--trigger-duration-ms", type=float, default=trigger["duration_ms"])
    parser.add_argument("--trigger-polarity", choices=("active_high", "active_low"), default=trigger["polarity"])
    parser.add_argument("--trigger-refractory-s", type=float, default=trigger["refractory_s"])
    parser.add_argument("--model-artifact", type=Path, default=defaults.path("model_artifact"))
    parser.add_argument("--controller", choices=controller_choices, default=runtime["default_controller"])
    parser.add_argument("--controller-config", type=Path,
                        help="JSON constructor settings for the selected controller")
    parser.add_argument("--esn-backend", choices=("auto", "numpy", "numba"), default=esn["backend"])
    parser.add_argument("--max-command-v", type=float)
    parser.add_argument("--max-slew-v-per-s", type=float)
    parser.add_argument("--dry-test-allow-sustained-ao", action="store_true",
                        default=runtime["allow_sustained_output_for_dry_test"],
                        help="scope/dummy-load only: disable charge, duty-cycle, and continuous-output trips")
    parser.add_argument("--record-dir", type=Path, default=defaults.path("record_dir"))
    parser.add_argument("--host", default=interface["host"])
    parser.add_argument("--port", type=int, default=interface["port"])
    parser.add_argument("--start-paused", action="store_true", default=interface["start_paused"])
    parser.add_argument("--no-browser", action="store_true", default=not interface["open_browser"])
    parser.add_argument("--run-seconds", type=float,
                        help="stop automatically; useful for soak tests")
    return parser

