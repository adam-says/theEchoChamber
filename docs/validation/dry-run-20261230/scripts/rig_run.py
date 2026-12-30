"""Drive one Echo Chamber rig run headless: chosen controller, armed, recording, then shutdown.

Usage: python rig_run.py <repo dir> <python exe> <block ms> <seconds> <filename tag> <controller> <settings json>
"""
import asyncio, json, subprocess, sys, time
import websockets

REPO, PY, BLOCK_MS, SECONDS, TAG = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
CONTROLLER, SETTINGS = sys.argv[6], json.loads(sys.argv[7])
PORT = 8766


async def main():
    app = subprocess.Popen([PY, "echoChamber.py", "--no-browser", "--port", str(PORT),
                            "--processing-block-ms", BLOCK_MS],  # monitor: the app's default
                           cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                ws = await websockets.connect(f"ws://127.0.0.1:{PORT}", max_size=None)
                break
            except OSError:
                await asyncio.sleep(0.5)
        else:
            raise SystemExit("app did not open its websocket")
        state, results = {}, {}

        async def pump():
            async for raw in ws:
                m = json.loads(raw)
                for k in ("armed", "is_acquiring", "fault", "telemetry", "controller", "trigger_duration_ms"):
                    if k in m:
                        state[k] = m[k]
                if m.get("type") == "command_result":
                    results[m.get("command")] = m
        pump_task = asyncio.create_task(pump())

        async def cmd(name, wait=True, **kw):
            results.pop(name, None)
            await ws.send(json.dumps(dict(command=name, **kw)))
            for _ in range(100):
                if name in results:
                    r = results[name]
                    if not r.get("ok"):
                        print(f"  {name} rejected: {r.get('error')}")
                    return r
                await asyncio.sleep(0.05)
            print(f"  {name}: no reply")

        await cmd("get_configuration")
        await cmd("start_acquisition")
        await asyncio.sleep(1.0)
        await cmd("set_mode", mode="closed-loop")
        await cmd("set_controller", controller=CONTROLLER)
        await cmd("set_controller_settings", settings=SETTINGS)
        width = state["trigger_duration_ms"]  # keep the app's default width
        print("  width the app starts with (ms):", width)
        if width > 0.2:
            raise SystemExit("unexpected default width")
        await cmd("set_output_settings", amplitude_v=5.0, duration_ms=width, polarity="active_high", refractory_s=0.01)
        for _ in range(30):
            r = await cmd("set_armed", armed=True)
            if r and r.get("ok"):
                break
            await asyncio.sleep(1.0)
        r = await cmd("start_recording", filename=TAG)
        print("  recording:", r and (r.get("recording_path") or r.get("path") or r.get("ok")))
        t0 = time.monotonic()
        while time.monotonic() - t0 < SECONDS:
            await asyncio.sleep(1.0)
            if state.get("fault"):
                print("  FAULT:", state["fault"])
                break
        await cmd("stop_recording")
        await cmd("set_armed", armed=False)
        tel = state.get("telemetry") or {}
        print("  telemetry:", {k: tel.get(k) for k in ("blocks", "max_block_ms", "late_blocks", "safety_trips")})
        print("  fault:", state.get("fault"))
        await ws.send(json.dumps({"command": "shutdown"}))
        pump_task.cancel()
    finally:
        try:
            app.wait(timeout=20)
        except subprocess.TimeoutExpired:
            app.kill()
            print("  app had to be killed")


asyncio.run(main())
