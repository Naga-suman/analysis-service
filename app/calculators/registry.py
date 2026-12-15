"""Finding calculators.

Three ways in, all ending in :func:`register`:

1. built-ins under ``app/calculators/builtin/`` (imported automatically);
2. modules named in ``ANALYSIS_PLUGINS`` (``pkg.module,other.module``);
3. installed packages that declare the entry-point group
   ``analysis_service.calculators`` (each entry point names a module or a
   :class:`Calculator` subclass).
"""

from __future__ import annotations

import importlib
import pkgutil
from importlib.metadata import entry_points

from app.calculators.base import Calculator
from app.errors import NotFoundError
from app.logging_setup import get_logger

logger = get_logger(__name__)

ENTRY_POINT_GROUP = "analysis_service.calculators"

_PENDING: list[type[Calculator]] = []


def register(cls: type[Calculator]) -> type[Calculator]:
    """Class decorator: make a calculator available."""
    if not getattr(cls, "id", None):
        raise TypeError(f"{cls.__name__} needs an 'id'")
    _PENDING.append(cls)
    if _REGISTRY is not None:
        _REGISTRY.add(cls)
    return cls


class CalculatorRegistry:
    def __init__(self) -> None:
        self._items: dict[str, Calculator] = {}

    def add(self, cls: type[Calculator]) -> None:
        existing = self._items.get(cls.id)
        if existing is not None and type(existing) is not cls:
            raise ValueError(f"calculator id '{cls.id}' is used by two classes")
        self._items[cls.id] = cls()

    def get(self, calc_id: str) -> Calculator:
        try:
            return self._items[calc_id]
        except KeyError:
            raise NotFoundError(
                f"Unknown calculator '{calc_id}'. Known: {', '.join(sorted(self._items))}."
            ) from None

    def all(self) -> list[Calculator]:
        return [self._items[k] for k in sorted(self._items)]

    def __contains__(self, calc_id: str) -> bool:
        return calc_id in self._items


_REGISTRY: CalculatorRegistry | None = None


def _import_builtins() -> None:
    import app.calculators.builtin as builtin

    for module in pkgutil.iter_modules(builtin.__path__):
        if not module.name.startswith("_"):
            importlib.import_module(f"{builtin.__name__}.{module.name}")


def _import_plugins(plugins: str) -> None:
    for name in filter(None, (p.strip() for p in plugins.split(","))):
        importlib.import_module(name)
        logger.info("Loaded calculator plugin module %s", name)
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        loaded = ep.load()
        if isinstance(loaded, type) and issubclass(loaded, Calculator):
            register(loaded)
        logger.info("Loaded calculator entry point %s", ep.name)


def get_registry(plugins: str | None = None) -> CalculatorRegistry:
    """The process-wide registry, built on first use."""
    global _REGISTRY
    if _REGISTRY is None:
        if plugins is None:
            from app.config import get_settings

            plugins = get_settings().analysis_plugins
        _import_builtins()
        _import_plugins(plugins)
        registry = CalculatorRegistry()
        for cls in _PENDING:
            registry.add(cls)
        _REGISTRY = registry
    return _REGISTRY
