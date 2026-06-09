from __future__ import annotations

from toy_math_domain.models import ArithmeticOperation, ProblemPresentation


_DISTRACTOR_SENTENCE = "The notebook on the table is blue."


def _answer_instruction(presentation: ProblemPresentation) -> str:
    if presentation.answer_format == "integer_only":
        return "Return only the final integer. No explanation."
    return 'Return valid JSON only:\n{"answer": <integer>}'


def _plain_task(operation: ArithmeticOperation) -> str:
    return (
        "Task:\n"
        f"a = {operation.a}\n"
        f"b = {operation.b}\n"
        f"operation = {operation.operation}"
    )


def _word_problem_task(operation: ArithmeticOperation) -> str:
    if operation.operation == "add":
        problem = (
            f"Mira has {operation.a} marbles. "
            f"She gets {operation.b} more marbles. "
            "How many marbles does Mira have now?"
        )
    elif operation.operation == "subtract":
        problem = (
            f"Mira has {operation.a} marbles. "
            f"She gives away {operation.b} marbles. "
            "How many marbles does Mira have now?"
        )
    else:
        problem = (
            f"There are {operation.a} boxes with "
            f"{operation.b} marbles in each box. "
            "How many marbles are there total?"
        )
    return f"Task:\n{problem}"


def build_math_prompt(
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
) -> str:
    if presentation.wording == "plain":
        task = _plain_task(operation)
    else:
        task = _word_problem_task(operation)

    if presentation.include_distractor:
        task = f"{task}\n{_DISTRACTOR_SENTENCE}"

    return "\n\n".join(
        [
            "You are a calculator.",
            task,
            _answer_instruction(presentation),
        ]
    )
