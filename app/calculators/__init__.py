"""Calculators: the pluggable units of analysis.

Adding a new technique means adding one :class:`Calculator` subclass decorated
with :func:`register`; nothing else in the service changes. See
``app/calculators/base.py`` for the contract and the README for plugins.
"""

from app.calculators.base import Calculator, NoParams
from app.calculators.registry import CalculatorRegistry, get_registry, register

__all__ = ["Calculator", "CalculatorRegistry", "NoParams", "get_registry", "register"]
