"""The calculator contract.

A calculator receives an OHLCV :class:`pandas.DataFrame` (columns ``open``,
``high``, ``low``, ``close``, ``volume`` and possibly ``oi``; index = bar open
time, oldest first, IST) and its validated parameters, and returns anything
JSON-serialisable.

It must be **pure**: no I/O, no global state, no dependence on wall-clock time.
That is what lets the service run it in a worker process, cache it, replay it
on history and run it live with identical results.

Declare:

* ``id`` (stable, lower_snake_case) and ``version`` (bump it when the output
  for the same input changes, so stored or cached results can be told apart);
* ``Params``, a pydantic model: validation, defaults and the JSON schema shown
  by ``GET /api/v1/calculators`` come from it;
* :meth:`warmup`: how many bars must precede the first bar whose output is
  meaningful (a 200-period SMA needs 200). The service loads that much extra
  history so results on the requested window are correct.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Generic, Literal, TypeVar

import pandas as pd
from pydantic import BaseModel, ConfigDict

Kind = Literal["indicator", "pattern", "signal", "other"]


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


P = TypeVar("P", bound=BaseModel)


class Calculator(ABC, Generic[P]):
    id: ClassVar[str]
    version: ClassVar[str] = "1"
    title: ClassVar[str] = ""
    description: ClassVar[str] = ""
    kind: ClassVar[Kind] = "other"
    Params: ClassVar[type[BaseModel]] = NoParams

    def parse_params(self, raw: dict[str, Any] | None) -> P:
        return self.Params.model_validate(raw or {})  # type: ignore[return-value]

    def warmup(self, params: P) -> int:
        """Bars needed before the first meaningful output. Default: none."""
        return 0

    def min_bars(self, params: P) -> int:
        """Fewest bars :meth:`compute` accepts at all."""
        return 1

    @abstractmethod
    def compute(self, frame: pd.DataFrame, params: P) -> Any:
        """Return a JSON-serialisable result for ``frame``."""
