from __future__ import annotations

import json
from types import SimpleNamespace

from controllers import registry
from controllers.types import ControllerAction, ControllerDiagnostics, StepResult


def test_one_registry_entry_loads_a_new_controller_everywhere(tmp_path, monkeypatch) -> None:
    class CustomController:
        name = "custom"

        def __init__(self, sample_rate_hz: float, *, threshold: float) -> None:
            self.sample_rate_hz = sample_rate_hz
            self.threshold = threshold

        def step(self, data):
            diagnostics = ControllerDiagnostics(
                self.name, True, True, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                "ready", data.generation,
            )
            return StepResult(ControllerAction(), diagnostics)

        def reset(self, *, keep_calibration: bool = False) -> None:
            pass

        def drain(self) -> None:
            pass

    registry_path = tmp_path / "controllers.json"
    registry_path.write_text(json.dumps({
        "format_tag": "echo-chamber-controller-registry-v1",
        "controllers": [
            {"id": "none", "display_name": "No controller", "module": None,
             "class_name": None, "constructor": "none",
             "requires_calibration": False, "parameters": []},
            {"id": "custom", "display_name": "Custom", "module": "controllers.custom",
             "class_name": "CustomController", "constructor": "sample_rate",
             "requires_calibration": False,
             "parameters": [{"key": "threshold", "label": "Threshold",
                              "kind": "number", "default": 1.0}]},
        ],
    }), encoding="utf-8")
    monkeypatch.setattr(registry, "REGISTRY_PATH", registry_path)
    monkeypatch.setattr(registry.importlib, "import_module",
                        lambda name: SimpleNamespace(CustomController=CustomController))
    registry.controller_definitions.cache_clear()
    try:
        assert registry.controller_ids() == ("none", "custom")
        assert registry.controller_catalog()[1]["display_name"] == "Custom"
        controller = registry.build_controller("custom", 20_000, {"threshold": 2.5})
        assert controller.sample_rate_hz == 20_000
        assert controller.threshold == 2.5
    finally:
        registry.controller_definitions.cache_clear()
