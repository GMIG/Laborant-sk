from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


ObservationScalar = bool | int | float
ObservationTypeName = Literal["bool", "int", "float"]
ConditionObservations = dict[str, list[ObservationScalar]]


class StatisticFunction(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    accepted_observation_types: list[ObservationTypeName]
    function: Callable[[ConditionObservations], Any]


def boolean_rate_by_condition(
    observations: ConditionObservations,
) -> dict[str, float]:
    rates: dict[str, float] = {}
    for condition, values in observations.items():
        _require_non_empty(condition, values)
        if any(type(value) is not bool for value in values):
            raise TypeError(
                f"condition {condition!r} expected bool observations"
            )
        rates[condition] = sum(1 for value in values if value) / len(values)
    return rates


def numeric_mean_by_condition(
    observations: ConditionObservations,
) -> dict[str, float]:
    means: dict[str, float] = {}
    for condition, values in observations.items():
        _require_non_empty(condition, values)
        if any(type(value) not in (int, float) for value in values):
            raise TypeError(
                f"condition {condition!r} expected numeric observations"
            )
        means[condition] = float(sum(values)) / len(values)
    return means


def numeric_standard_deviation_by_condition(
    observations: ConditionObservations,
) -> dict[str, float]:
    standard_deviations: dict[str, float] = {}
    for condition, values in observations.items():
        _require_non_empty(condition, values)
        if any(type(value) not in (int, float) for value in values):
            raise TypeError(
                f"condition {condition!r} expected numeric observations"
            )
        mean = float(sum(values)) / len(values)
        standard_deviations[condition] = math.sqrt(
            sum((value - mean) ** 2 for value in values) / len(values)
        )
    return standard_deviations


STATISTIC_FUNCTIONS: list[StatisticFunction] = [
    StatisticFunction(
        name="boolean_rate_by_condition",
        description="Computes the proportion of True observations per condition.",
        accepted_observation_types=["bool"],
        function=boolean_rate_by_condition,
    ),
    StatisticFunction(
        name="numeric_mean_by_condition",
        description="Computes the mean numeric observation per condition.",
        accepted_observation_types=["int", "float"],
        function=numeric_mean_by_condition,
    ),
    StatisticFunction(
        name="numeric_standard_deviation_by_condition",
        description="Computes the population standard deviation per condition.",
        accepted_observation_types=["int", "float"],
        function=numeric_standard_deviation_by_condition,
    ),
]


def statistic_functions_for_prompt() -> list[dict[str, Any]]:
    return [
        statistic.model_dump(mode="json", exclude={"function"})
        for statistic in STATISTIC_FUNCTIONS
    ]


def statistic_function_by_name(name: str) -> StatisticFunction:
    for statistic in STATISTIC_FUNCTIONS:
        if statistic.name == name:
            return statistic
    raise KeyError(f"unknown statistic function: {name}")


def _require_non_empty(
    condition: str,
    values: list[ObservationScalar],
) -> None:
    if not values:
        raise ValueError(f"condition {condition!r} has no observations")
