from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class OfflineUiContractTests(unittest.TestCase):
    def test_monitor_has_no_remote_dependencies(self) -> None:
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('src="http://', html)
        self.assertNotIn('src="https://', html)
        self.assertNotIn('href="http://', html)
        self.assertNotIn('href="https://', html)
        self.assertIn("assets/vendor/uplot/uPlot.iife.min.js", html)
        self.assertTrue((ROOT / "assets/vendor/uplot/uPlot.iife.min.js").is_file())
        self.assertTrue((ROOT / "assets/vendor/uplot/uPlot.min.css").is_file())
        self.assertTrue((ROOT / "assets/vendor/uplot/LICENSE").is_file())

    def test_safety_and_acquisition_controls_are_present(self) -> None:
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        for token in (
            'id="btn-acq"',
            'id="btn-arm"',
            'id="arm-status"',
            'id="closed-loop-controller-section"',
            'id="closed-loop-output-section"',
            'id="fault-panel"',
            'id="controller-parameter-fields"',
            'id="tab-advanced"',
            'id="apply-output-settings"',
            '<option value="none">No controller</option>',
            "window.location.hostname",
            "command: 'set_armed'",
            "command: 'set_output_settings'",
        ):
            self.assertIn(token, html)
        self.assertNotIn('id="feature-diagnostics"', html)
        self.assertLess(html.index('id="channel-name-0"'), html.index('id="controller-select"'))
        self.assertIn('id="hardware-device"', html)
        self.assertIn('id="hardware-gain0"', html)
        self.assertIn('id="hardware-gain1"', html)
        self.assertIn('data-controller-parameter', html)
        self.assertIn('msg.controller_catalog', html)
        self.assertIn("command: 'set_controller_settings'", html)
        self.assertIn("command: 'set_amplifier_gain'", html)
        self.assertIn("command: 'set_channel_labels'", html)
        self.assertIn("if (!editableFieldsInitialized && triggerPolarity", html)
        for field in ("trigger-amplitude", "trigger-duration", "trigger-refractory",
                      "hardware-gain0", "hardware-gain1"):
            self.assertRegex(html, rf'<input id="{field}"[^>]* disabled>')
            self.assertNotRegex(html, rf'<input id="{field}"[^>]*\bvalue=')
        self.assertNotIn("document.activeElement", html)


if __name__ == "__main__":
    unittest.main()
