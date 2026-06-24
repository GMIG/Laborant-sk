from __future__ import annotations

import pytest

from labrat_sk import statistics
from labrat_sk.statistics import (
    STATISTIC_FUNCTIONS,
    StatisticFunction,
    boolean_rate_by_condition,
    numeric_mean_by_condition,
    statistic_function_by_name,
    statistic_functions_for_prompt,
)


def test_statistic_function_stores_metadata_and_callable() -> None:
    statistic = StatisticFunction(
        name="boolean_rate_by_condition",
        description="Computes the proportion of True observations per condition.",
        accepted_observation_types=["bool"],
        function=boolean_rate_by_condition,
    )

    assert statistic.name == "boolean_rate_by_condition"
    assert statistic.accepted_observation_types == ["bool"]
    assert statistic.function is boolean_rate_by_condition


def test_statistic_functions_for_prompt_excludes_callables() -> None:
    payload = statistic_functions_for_prompt()

    assert payload
    assert all("function" not in item for item in payload)
    assert {
        "name",
        "description",
        "accepted_observation_types",
    }.issubset(payload[0])


def test_statistic_function_names_are_unique() -> None:
    names = [statistic.name for statistic in STATISTIC_FUNCTIONS]

    assert len(names) == len(set(names))


def test_statistic_function_by_name_returns_registered_function() -> None:
    statistic = statistic_function_by_name("boolean_rate_by_condition")

    assert statistic.name == "boolean_rate_by_condition"
    assert statistic.function is boolean_rate_by_condition


def test_standard_deviation_statistic_is_registered() -> None:
    statistic = statistic_function_by_name(
        "numeric_standard_deviation_by_condition"
    )

    assert statistic.name == "numeric_standard_deviation_by_condition"
    assert (
        statistic.description
        == "Computes the population standard deviation per condition."
    )
    assert statistic.function is statistics.numeric_standard_deviation_by_condition


def test_statistic_function_by_name_rejects_unknown_name() -> None:
    with pytest.raises(KeyError, match="unknown statistic function"):
        statistic_function_by_name("missing")


def test_boolean_rate_by_condition_computes_true_proportion() -> None:
    result = boolean_rate_by_condition(
        {
            "plain": [True, True, False],
            "word_problem": [False, True],
        }
    )

    assert result == {"plain": 2 / 3, "word_problem": 0.5}


def test_boolean_rate_by_condition_rejects_non_bool_values() -> None:
    with pytest.raises(TypeError, match="expected bool observations"):
        boolean_rate_by_condition({"plain": [True, 1]})


def test_numeric_mean_by_condition_computes_mean() -> None:
    result = numeric_mean_by_condition(
        {
            "short": [1, 2, 3],
            "long": [2.5, 3.5],
        }
    )

    assert result == {"short": 2.0, "long": 3.0}


def test_numeric_mean_by_condition_rejects_bool_values() -> None:
    with pytest.raises(TypeError, match="expected numeric observations"):
        numeric_mean_by_condition({"plain": [True]})


def test_numeric_standard_deviation_by_condition_computes_population_standard_deviation() -> None:
    result = statistics.numeric_standard_deviation_by_condition(
        {
            "constant": [3, 3, 3],
            "spread": [2, 4, 4, 4, 5, 5, 7, 9],
        }
    )

    assert result == {"constant": 0.0, "spread": 2.0}


def test_numeric_standard_deviation_by_condition_rejects_bool_values() -> None:
    with pytest.raises(TypeError, match="expected numeric observations"):
        statistics.numeric_standard_deviation_by_condition({"plain": [True]})
