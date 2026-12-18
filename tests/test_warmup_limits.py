"""Every calculator must be usable through the API with its default parameters."""

from app.calculators.registry import get_registry
from app.config import Settings

REQUIRED = {"system_test": {"system": "weekly_rule"}}


def test_default_warmups_fit_in_max_bars():
    limit = Settings.model_fields["max_bars"].default
    too_long = {}
    for calc in get_registry().all():
        need = calc.warmup(calc.parse_params(REQUIRED.get(calc.id)))
        if need + 250 > limit:  # 250 bars is the default window of /analyze
            too_long[calc.id] = need
    assert too_long == {}
