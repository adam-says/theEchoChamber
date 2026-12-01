import json

import h5py
import numpy as np

from tools.ao_latency import load, rising_edges


def test_offsets_event_indices_and_finds_loopback_edges(tmp_path):
    rate, first = 20000, 1000
    ai = np.zeros((2, 4000), dtype=np.float32)
    ai[1, 1600:1700] = 1.0  # looped-back pulse 30 ms after a decision at file sample 1000
    path = tmp_path / "r.h5"
    with h5py.File(path, "w") as f:
        f.attrs["sample_rate_hz"] = rate
        f.attrs["first_ai_sample_index"] = first
        f.attrs["metadata_json"] = json.dumps({"run_log": "missing_run.log"})
        f.create_dataset("signals/ai_raw_V", data=ai)
        f.create_dataset("signals/ao_command_V", data=np.zeros((1, 4000), dtype=np.float32))
        dt = np.dtype([("stage", "S24"), ("source_sample_index", "<u8"), ("latest_sample_index", "<u8")])
        f.create_dataset("events/action_stages", data=np.array([(b"ao_commit", first + 1000, first + 1200)], dt))
    _, monitor, _, got_rate, stages, log = load(path, "ai1")
    assert got_rate == rate and log is None
    assert rising_edges(monitor, 0.5).tolist() == [1600]
    assert stages["source_sample_index"].tolist() == [1000]
    assert stages["latest_sample_index"].tolist() == [1200]
