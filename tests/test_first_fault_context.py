from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import benchmarkControllers as benchmark


class FirstFaultContextTests(unittest.TestCase):
    def test_runtime_fault_records_bounded_recent_block_timing(self) -> None:
        app = benchmark.app
        with tempfile.TemporaryDirectory() as directory:
            config = benchmark._make_config("rule", Path(directory))
            harness = benchmark._Harness(
                config, "first-fault-context", {"configuration": app.serializable_config(config)},
            )
            try:
                for block in range(40):
                    harness.process(
                        480_000 + block * config.chunk_size,
                        np.zeros((2, config.chunk_size), dtype=np.float64),
                        ("CA3", "Cortex"), ("CA3", "EC"), 1,
                    )
                harness.state.fault("runtime AO fault observed")
                metrics = harness.finish()
            except BaseException:
                harness.abort()
                raise

        self.assertEqual(metrics.runtime_fault, "runtime AO fault observed")
        self.assertEqual(metrics.processed_blocks, 40)
        rows = metrics.fault_context
        self.assertEqual(len(rows), benchmark.FAULT_CONTEXT_BLOCKS)
        self.assertEqual(rows[0]["source_sample_index"], 480_000 + 8 * config.chunk_size)
        self.assertEqual(rows[-1]["source_sample_index"], 480_000 + 39 * config.chunk_size)
        self.assertTrue(all(row["wall_ms"] >= 0.0 for row in rows))
        acceptance = benchmark.evaluate_case_acceptance(
            metrics, "matrix", requested_scope="full_replay_case")
        self.assertFalse(acceptance["full_acceptance_passed"])


if __name__ == "__main__":
    unittest.main()
