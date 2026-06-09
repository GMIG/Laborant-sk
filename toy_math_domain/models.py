from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ArithmeticOperationName = Literal["add", "subtract", "multiply"]
PresentationWording = Literal["plain", "word_problem"]
AnswerFormat = Literal["integer_only", "json"]
ModelProvider = Literal["ollama", "openrouter"]
ObservationValue = bool | int | float | str


class ArithmeticOperation(BaseModel):
    a: int
    b: int
    operation: ArithmeticOperationName


class ProblemPresentation(BaseModel):
    wording: PresentationWording
    answer_format: AnswerFormat
    include_distractor: bool = False


class MathModelResult(BaseModel):
    operation: ArithmeticOperation
    presentation: ProblemPresentation
    model: str
    prompt: str
    raw_output: str
    success: bool
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Observation(BaseModel):
    metric_name: str
    value: ObservationValue
    details: str | None = None
