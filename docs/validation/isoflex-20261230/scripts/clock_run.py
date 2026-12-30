"""App drives the ISO-Flex: PID held at its 2 Hz limit for 30 s, app defaults, 5 V. Uses the dry run's headless driver."""
import json, os, subprocess, sys
REPO = r"C:\Users\adam\Documents\ECHOCHAMBER\theEchoChamber-refactor-simple-multicontroller"
PID = {"kp": 1.0, "ki": 0.0, "kd": 0.0, "target_z": -5.0, "direction": 1, "max_rate_hz": 2.0,
       "update_ms": 5.0, "derivative_tau_s": 0.02, "band_hz": [100.0, 250.0]}
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dry_rig_run.py"), REPO,
                sys.executable, "10", "30", "clock_times_pid", "pid", json.dumps(PID)], check=False)
