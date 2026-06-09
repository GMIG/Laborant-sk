from __future__ import annotations

from toy_math_domain import ArithmeticOperation, ProblemPresentation, build_math_prompt


def test_build_plain_integer_prompt_matches_required_template() -> None:
    prompt = build_math_prompt(
        ArithmeticOperation(a=2, b=3, operation="add"),
        ProblemPresentation(wording="plain", answer_format="integer_only"),
    )

    assert prompt == (
        "You are a calculator.\n\n"
        "Task:\n"
        "a = 2\n"
        "b = 3\n"
        "operation = add\n\n"
        "Return only the final integer. No explanation."
    )


def test_build_plain_json_prompt_matches_required_template() -> None:
    prompt = build_math_prompt(
        ArithmeticOperation(a=8, b=5, operation="subtract"),
        ProblemPresentation(wording="plain", answer_format="json"),
    )

    assert prompt == (
        "You are a calculator.\n\n"
        "Task:\n"
        "a = 8\n"
        "b = 5\n"
        "operation = subtract\n\n"
        "Return valid JSON only:\n"
        '{"answer": <integer>}'
    )


def test_build_word_problem_prompt_uses_operation_values() -> None:
    prompt = build_math_prompt(
        ArithmeticOperation(a=4, b=6, operation="multiply"),
        ProblemPresentation(wording="word_problem", answer_format="integer_only"),
    )

    assert prompt.startswith("You are a calculator.\n\nTask:\n")
    assert "4 boxes" in prompt
    assert "6 marbles in each box" in prompt
    assert prompt.endswith("Return only the final integer. No explanation.")


def test_build_prompt_can_include_distractor_sentence() -> None:
    prompt = build_math_prompt(
        ArithmeticOperation(a=10, b=7, operation="subtract"),
        ProblemPresentation(
            wording="word_problem",
            answer_format="json",
            include_distractor=True,
        ),
    )

    assert "The notebook on the table is blue." in prompt
    assert "Return valid JSON only:" in prompt
    assert '{"answer": <integer>}' in prompt
