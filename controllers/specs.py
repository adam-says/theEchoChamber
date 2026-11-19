"""Compatibility names for the JSON-backed controller registry."""

from .registry import ControllerDefinition as ControllerSpec, controller_catalog

ParameterSpec = dict

__all__ = ["ControllerSpec", "ParameterSpec", "controller_catalog"]
