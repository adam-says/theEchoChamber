"""Run the controller keep-up set on the rig: each controller 180 s, 10 ms blocks, AI7 monitor."""
import json, subprocess, sys, time
REPO = r"C:\Users\adam\Documents\ECHOCHAMBER\theEchoChamber-refactor-simple-multicontroller"
PY = sys.executable
# The settings command needs every parameter; {} leaves the defaults (rejected for ESN, which has none here).
PID = {"kp": 1.0, "ki": 0.0, "kd": 0.0, "target_z": 2.0, "direction": 1, "max_rate_hz": 2.0,
       "update_ms": 5.0, "derivative_tau_s": 0.02, "band_hz": [100.0, 250.0]}
RUNS = [("rule", {}), ("pid", PID), ("esn", {})]
if len(sys.argv) > 1:
    RUNS = [r for r in RUNS if r[0] in sys.argv[1:]]
for name, settings in RUNS:
    tag = time.strftime("%Y%m%d_%H%M%S") + f"_keepup_{name}_10ms"
    print(f"== {tag} {settings}", flush=True)
    subprocess.run([PY, "rig_run_ctrl.py", REPO, PY, "10", "180", tag, name, json.dumps(settings)], check=False)
    time.sleep(3)
