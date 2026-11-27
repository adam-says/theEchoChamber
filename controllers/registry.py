"""Single source of truth for installed Echo Chamber controllers."""
from __future__ import annotations

import importlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

REGISTRY_PATH = Path(__file__).with_name("controllers.json")
_ID = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class ControllerDefinition:
    controller_id: str
    display_name: str
    module: str | None
    class_name: str | None
    constructor: str
    requires_calibration: bool
    parameters: tuple[dict[str, Any], ...]

    @property
    def defaults(self) -> dict[str, Any]:
        return {
            item["key"]: item.get("default")
            for item in self.parameters
            if item.get("target", "constructor") == "constructor"
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "controller_id": self.controller_id,
            "display_name": self.display_name,
            "requires_calibration": self.requires_calibration,
            "parameters": [dict(item) for item in self.parameters],
        }


@lru_cache(maxsize=1)
def controller_definitions() -> tuple[ControllerDefinition, ...]:
    document = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    if document.get("format_tag") != "echo-chamber-controller-registry-v1":
        raise ValueError("unsupported controller registry format")
    rows = document.get("controllers")
    if not isinstance(rows, list) or not rows:
        raise ValueError("controller registry must contain a non-empty controllers list")
    definitions: list[ControllerDefinition] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each controller registry entry must be an object")
        controller_id = str(row.get("id", ""))
        if not _ID.fullmatch(controller_id) or controller_id in seen:
            raise ValueError(f"invalid or duplicate controller id: {controller_id!r}")
        seen.add(controller_id)
        # Ordinary plug-ins all use the standard sample-rate constructor. The
        # field is only needed by built-in adapters such as ``none`` and ESN.
        constructor = str(row.get("constructor", "sample_rate"))
        if constructor not in {"none", "sample_rate", "esn_bridge"}:
            raise ValueError(f"unsupported constructor for {controller_id}: {constructor}")
        parameters = row.get("parameters", [])
        if not isinstance(parameters, list):
            raise ValueError(f"parameters for {controller_id} must be a list")
        keys = [str(item.get("key", "")) for item in parameters if isinstance(item, dict)]
        if len(keys) != len(parameters) or len(keys) != len(set(keys)) or any(not key for key in keys):
            raise ValueError(f"invalid parameter definitions for {controller_id}")
        definitions.append(ControllerDefinition(
            controller_id=controller_id,
            display_name=str(row.get("display_name") or controller_id),
            module=None if row.get("module") is None else str(row["module"]),
            class_name=None if row.get("class_name") is None else str(row["class_name"]),
            constructor=constructor,
            requires_calibration=bool(row.get("requires_calibration", False)),
            parameters=tuple(dict(item) for item in parameters),
        ))
    if definitions[0].controller_id != "none" or definitions[0].constructor != "none":
        raise ValueError("the first controller registry entry must be the none controller")
    return tuple(definitions)


def controller_definition(controller_id: str) -> ControllerDefinition:
    match = next((item for item in controller_definitions()
                  if item.controller_id == controller_id), None)
    if match is None:
        raise ValueError(f"controller {controller_id!r} is not registered")
    return match


def controller_ids() -> tuple[str, ...]:
    return tuple(item.controller_id for item in controller_definitions())


def controller_catalog() -> list[dict[str, Any]]:
    return [item.as_dict() for item in controller_definitions()]


def controller_settings_for(controller_id: str,
                            supplied: dict[str, Any] | None = None) -> dict[str, Any]:
    definition = controller_definition(controller_id)
    if definition.constructor not in {"sample_rate"}:
        if supplied:
            raise ValueError(f"{controller_id} does not accept constructor settings")
        return {}
    settings = dict(definition.defaults)
    if supplied:
        unknown = set(supplied) - set(settings)
        if unknown:
            raise ValueError(f"unknown {controller_id} settings: {sorted(unknown)}")
        settings.update(supplied)
    for parameter in definition.parameters:
        key = parameter["key"]
        if key not in settings:
            continue
        value = settings[key]
        kind = parameter.get("kind")
        if kind == "number_pair":
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"{key} must contain exactly two numbers")
            settings[key] = tuple(float(item) for item in value)
        elif kind == "channel":
            settings[key] = int(value)
        elif kind == "number":
            settings[key] = float(value)
        elif kind == "choice":
            # HTML selects return strings; keep the type declared by the catalog.
            matches = [choice for choice in parameter["choices"]
                       if str(choice) == str(value)]
            if len(matches) != 1:
                raise ValueError(f"{key} must be one of {parameter['choices']}")
            settings[key] = matches[0]
    return settings


def complete_controller_settings(controller_id: str,
                                 supplied: dict[str, Any]) -> dict[str, Any]:
    definition = controller_definition(controller_id)
    expected = set(definition.defaults)
    missing = expected - set(supplied)
    if missing:
        raise ValueError(f"controller settings transaction is incomplete; missing {sorted(missing)}")
    return controller_settings_for(controller_id, supplied)


def build_controller(controller_id: str, sample_rate_hz: float,
                     settings: dict[str, Any] | None = None) -> Any:
    definition = controller_definition(controller_id)
    if definition.constructor != "sample_rate":
        raise ValueError(f"{controller_id} is not a sample-rate controller")
    if not definition.module or not definition.class_name:
        raise ValueError(f"{controller_id} has no controller class")
    module = importlib.import_module(definition.module)
    controller_type = getattr(module, definition.class_name)
    controller = controller_type(sample_rate_hz, **controller_settings_for(controller_id, settings))
    for method in ("step", "reset", "drain"):
        if not callable(getattr(controller, method, None)):
            raise TypeError(f"{controller_id} controller is missing {method}()")
    if str(getattr(controller, "name", "")) != controller_id:
        raise ValueError(f"{controller_id} controller class must declare name = {controller_id!r}")
    return controller

