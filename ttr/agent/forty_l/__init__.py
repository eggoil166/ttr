"""Importable alias for the 40 LINES agent package."""

from importlib import import_module

_forty_l = import_module("ttr.agent.40l")

__all__ = list(_forty_l.__all__)

globals().update({name: getattr(_forty_l, name) for name in __all__})
