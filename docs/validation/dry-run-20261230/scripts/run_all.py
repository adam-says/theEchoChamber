"""Dry run before the first experiment: app defaults, 5 V, AO0 -> AI1 + AI7, AI0 grounded."""
import json, os, subprocess, sys, time
REPO = r"C:\Users\adam\Documents\ECHOCHAMBER\theEchoChamber-refactor-simple-multicontroller"
HERE = os.path.dirname(os.path.abspath(__file__))
# target_z far below the signal keeps PID at its 2 Hz limit, so pulses come steadily.
PID = {"kp": 1.0, "ki": 0.0, "kd": 0.0, "target_z": -5.0, "direction": 1, "max_rate_hz": 2.0,
       "update_ms": 5.0, "derivative_tau_s": 0.02, "band_hz": [100.0, 250.0]}
RULE = {"lower_z": 1.5, "upper_z": 3.0, "band_hz": [100.0, 250.0]}
for name, settings, seconds in [("pid", PID, 50), ("rule", RULE, 30), ("esn", {}, 30)]:
    print("==", name, flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, "dry_rig_run.py"), REPO, sys.executable, "10", str(seconds),
                    "dryrun_" + name, name, json.dumps(settings)], check=False)
    time.sleep(2)
