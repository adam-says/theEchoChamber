"""Time different ways of firing one AO pulse on the NI board, without the app.

Wiring: AO0 -> AI7 (the monitor). Disconnect the stimulus isolator from tissue
first; this script fires real pulses.

For every pulse the script notes the newest AI sample the driver has handed to
the host, fires the pulse, and later finds the pulse's rising edge on AI7. The
gap is the closed-loop round trip that matters for the app: how stale the input
is when we act, plus how long the output takes to appear. It is measured on the
AI sample clock, so Windows timer jitter does not enter it.

Methods:
  finite     a preloaded finite AO task, started for each pulse (what the app does now)
  on_demand  an untimed AO task: write the high level, sleep, write 0
  retrig     the same preloaded finite AO pulse, started once and armed to retrigger on
             every rising edge at --trigger (a PFI pin); each pulse is fired by one
             on-demand digital write to --do-line, which must reach that PFI pin (the same
             pin, e.g. port1/line0 = PFI0, or a wire from e.g. port0/line0 to PFI0)

Each method can be repeated with different AI USB transfer sizes, which control
how long acquired samples wait on the board before reaching the host.

Example:
    python tools/ni_pulse_latency.py --device Dev1 --usb-xfer-sizes default 2048 512
"""
from __future__ import annotations

import argparse
import contextlib
import time

import numpy as np


def pair_delays(edges: np.ndarray, fired_at: np.ndarray, window: int) -> np.ndarray:
    """Samples from each firing to the first monitor edge after it; NaN if none within window."""
    k = np.searchsorted(edges, fired_at)
    found = k < edges.size
    gaps = np.full(fired_at.size, np.nan)
    gaps[found] = edges[k[found]] - fired_at[found]
    gaps[gaps > window] = np.nan
    return gaps


def edges(x: np.ndarray, level: float, rising: bool = True) -> np.ndarray:
    above = x > level
    hit = above[1:] & ~above[:-1] if rising else ~above[1:] & above[:-1]
    return np.flatnonzero(hit) + 1


def stats(values) -> str:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return "no data"
    return (f"median {np.median(v):6.2f}  p95 {np.percentile(v, 95):6.2f}  "
            f"max {v.max():6.2f} ms  (n={v.size})")


def run(args, method: str, xfer_size) -> None:
    import nidaqmx
    from nidaqmx.constants import AcquisitionType, TerminalConfiguration
    from nidaqmx.stream_readers import AnalogSingleChannelReader

    rate = args.rate
    width = max(1, round(args.width_ms * rate / 1000))
    chunks, fired_at, call_ms = [], [], []
    with contextlib.ExitStack() as stack:
        ai = stack.enter_context(nidaqmx.Task("latency_ai"))
        ch = ai.ai_channels.add_ai_voltage_chan(f"{args.device}/{args.monitor}", min_val=-10, max_val=10,
                                                terminal_config=TerminalConfiguration[args.terminal_config])
        if xfer_size != "default":
            try:
                ch.ai_usb_xfer_req_size = int(xfer_size)
            except Exception as exc:
                print(f"  {method} / USB transfer {xfer_size}: not accepted by the driver ({exc}); skipped")
                return
        ai.timing.cfg_samp_clk_timing(rate, sample_mode=AcquisitionType.CONTINUOUS,
                                      samps_per_chan=int(rate * 10))
        reader = AnalogSingleChannelReader(ai.in_stream)

        ao = stack.enter_context(nidaqmx.Task("latency_ao"))
        ao.ao_channels.add_ao_voltage_chan(f"{args.device}/{args.ao}", min_val=-10, max_val=10)
        if method in ("finite", "retrig"):
            wave = np.zeros(width + 1)
            wave[:width] = args.amplitude  # trailing zero leaves AO at 0 V after the pulse
            ao.timing.cfg_samp_clk_timing(rate, sample_mode=AcquisitionType.FINITE, samps_per_chan=wave.size)
            ao.write(wave, auto_start=False)
            ao.control(nidaqmx.constants.TaskMode.TASK_COMMIT)
        else:
            ao.write(0.0)
        stack.callback(_zero, args)
        if method == "retrig":
            do = stack.enter_context(nidaqmx.Task("latency_do"))
            try:
                do.do_channels.add_do_chan(f"{args.device}/{args.do_line}")
                do.write(False)
                ao.triggers.start_trigger.cfg_dig_edge_start_trig(f"/{args.device}/{args.trigger}")
                ao.triggers.start_trigger.retriggerable = True
                ao.start()  # armed once; each DO rising edge now plays the pulse
            except Exception as exc:
                print(f"  retrig ({args.do_line} -> {args.trigger}): not accepted by the driver ({exc}); skipped")
                return

        def drain():
            n = ai.in_stream.avail_samp_per_chan
            if n:
                buf = np.empty(n)
                reader.read_many_sample(buf, number_of_samples_per_channel=n, timeout=2.0)
                chunks.append(buf)

        ai.start()
        time.sleep(0.5)  # let the acquisition settle before the first pulse
        for _ in range(args.pulses):
            drain()
            # Newest sample the host could have acted on right now.
            fired_at.append(int(ai.in_stream.total_samp_per_chan_acquired))
            t0 = time.perf_counter()
            if method == "finite":
                ao.start()
                call_ms.append((time.perf_counter() - t0) * 1000)
                ao.wait_until_done(timeout=2.0)
                ao.stop()
            elif method == "retrig":
                do.write(True)
                call_ms.append((time.perf_counter() - t0) * 1000)
                do.write(False)  # the pulse width comes from the AO clock, not from this line
            else:
                ao.write(args.amplitude)
                call_ms.append((time.perf_counter() - t0) * 1000)
                time.sleep(args.width_ms / 1000)
                ao.write(0.0)
            end = time.perf_counter() + args.interval
            while time.perf_counter() < end:
                drain()
                time.sleep(0.002)
        time.sleep(0.3)
        drain()

    x = np.concatenate(chunks)
    level = args.amplitude / 2
    up, down = edges(x, level), edges(x, level, rising=False)
    gaps = pair_delays(up, np.asarray(fired_at), window=int(0.5 * rate))
    widths = [(down[j] - u) * 1000 / rate for u in up
              for j in [np.searchsorted(down, u)] if j < down.size]
    label = f"{method} / USB transfer {xfer_size}"
    print(f"\n{label}: {args.pulses} fired, {int(np.isfinite(gaps).sum())} seen on {args.monitor}")
    print(f"  round trip (newest AI sample -> edge)  {stats(gaps * 1000 / rate)}")
    print(f"  host call that fires the pulse         {stats(call_ms)}")
    print(f"  measured pulse width                   {stats(widths)}")


def _zero(args) -> None:
    import nidaqmx
    with contextlib.suppress(Exception), nidaqmx.Task("latency_zero") as t:
        t.ao_channels.add_ao_voltage_chan(f"{args.device}/{args.ao}", min_val=-10, max_val=10)
        t.write(0.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="Dev1")
    p.add_argument("--ao", default="ao0")
    p.add_argument("--monitor", default="ai7", help="AI channel wired to the AO output")
    p.add_argument("--terminal-config", default="RSE", choices=("RSE", "NRSE", "DIFF"))
    p.add_argument("--rate", type=float, default=20000.0, help="AI and AO sample rate (Hz)")
    p.add_argument("--pulses", type=int, default=100, help="pulses per method")
    p.add_argument("--interval", type=float, default=0.2, help="seconds between pulses")
    p.add_argument("--width-ms", type=float, default=5.0)
    p.add_argument("--amplitude", type=float, default=1.0, help="pulse level in V (max 5)")
    p.add_argument("--methods", nargs="+", default=["finite", "on_demand"],
                   choices=("finite", "on_demand", "retrig"))
    p.add_argument("--do-line", default="port1/line0", help="digital line written to fire 'retrig'")
    p.add_argument("--trigger", default="PFI0", help="PFI pin the 'retrig' AO task listens to")
    p.add_argument("--usb-xfer-sizes", nargs="+", default=["default"],
                   help="AI USB transfer request sizes in bytes to try, or 'default'")
    args = p.parse_args()
    if not 0 < args.amplitude <= 5:
        raise SystemExit("--amplitude must be between 0 and 5 V")
    print(f"Firing {args.amplitude} V, {args.width_ms} ms pulses on {args.device}/{args.ao}; "
          f"watching {args.monitor}. Isolator must be disconnected from tissue.")
    try:
        for xfer in args.usb_xfer_sizes:
            for method in args.methods:
                run(args, method, xfer)
    finally:
        _zero(args)


if __name__ == "__main__":
    main()
