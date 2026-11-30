from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import benchmarkControllers as benchmark
from benchmarkControllers import _Harness, run_replay_case


class HarnessProgressWriterTests(unittest.TestCase):
    def test_short_harness_writes_progress_lines_and_preserves_final_quantiles(self) -> None:
        trace = Path(benchmark.app.__file__).resolve().parent / "sample" / "test_AI0_AI1.h5"
        original_finish = _Harness.finish
        observed: list[float] = []

        def capture_final_latency_input(harness):
            observed.extend(np.asarray(harness.latencies_ns, dtype=np.float64) / 1e6)
            return original_finish(harness)

        with tempfile.TemporaryDirectory() as directory:
            progress_path = Path(directory) / "progress.jsonl"
            with patch.object(_Harness, "finish", capture_final_latency_input):
                metrics, _environment = run_replay_case(
                    trace, "rule", limit_seconds=0.25, paced=True,
                    progress_path=progress_path, progress_interval_s=0.0,
                    recording_dir=Path(directory) / "recordings",
                )
            events = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines()]
        progress = [event for event in events if event.get("type") == "run_progress"]
        self.assertTrue(progress)
        self.assertEqual(progress[-1]["processed_blocks"], metrics.processed_blocks)
        self.assertEqual(events[-1]["type"], "run_complete")
        self.assertEqual(events[-1]["processed_blocks"], metrics.processed_blocks)
        self.assertEqual(len(observed), metrics.processed_blocks)
        self.assertEqual(metrics.process_p99_ms, float(np.percentile(observed, 99)))


if __name__ == "__main__":
    unittest.main()
