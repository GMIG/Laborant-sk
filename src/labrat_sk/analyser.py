from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from lab_core.config import ProviderSettings, load_provider_settings
from lab_core.llm.client import build_chat_model
from lab_core.llm.content import message_content_text
from labrat_sk.models import LabratSessionState, ReportResult
from labrat_sk.settings import LabratSettings, load_labrat_settings
from labrat_sk.tracing import configure_langsmith_environment, langsmith_runnable_config


DEFAULT_ANALYSER_PROMPT_PATH = (
    Path(__file__).resolve().parents[2] / "prompts" / "labrat_analyser.md"
)

REPORT_CONSTRAINTS = (
    "Use trial_results only as raw audit context. Do not compute new statistics "
    "from it. Do not override the supplied statistics. Base the verdict on the "
    "supplied statistics and observations. Do not say the hypothesis is proven. "
    "Use only Supported, Not supported, or Inconclusive as the verdict label."
)


class AnalyserPromptInputs(BaseModel):
    analyser_input_json: str
    report_constraints: str


def build_analyser_input_summary(session: LabratSessionState) -> dict[str, Any]:
    if session.experiment_design is None:
        raise ValueError("experiment design is required before report generation")
    execution = session.latest_execution_result
    if execution is None or not execution.success:
        raise ValueError(
            "successful execution result is required before report generation"
        )
    if execution.observations is None:
        raise ValueError("execution observations are required before report generation")
    if execution.statistics is None:
        raise ValueError("execution statistics are required before report generation")

    design = session.experiment_design
    evaluator = design.selected_evaluator_name
    if not evaluator:
        evaluator = f"script-local evaluator: {design.script_local_evaluator_rationale}"

    return {
        "hypothesis": design.hypothesis,
        "selected_independent_variable_name": (
            design.selected_independent_variable_name
        ),
        "conditions": [
            condition.model_dump(mode="json") for condition in design.conditions
        ],
        "selected_runner_name": design.selected_runner_name,
        "selected_evaluator_name": evaluator,
        "selected_statistic_function_name": (
            design.selected_statistic_function_name
        ),
        "replicates_per_condition": design.replicates_per_condition,
        "observations": execution.observations,
        "statistics": execution.statistics,
        "trial_results": execution.trial_results,
    }


def render_analyser_prompt(
    inputs: AnalyserPromptInputs,
    *,
    prompt_path: Path | None = None,
) -> str:
    path = prompt_path or DEFAULT_ANALYSER_PROMPT_PATH
    prompt = path.read_text(encoding="utf-8")
    replacements = {
        "ANALYSER_INPUT_JSON": inputs.analyser_input_json,
        "REPORT_CONSTRAINTS": inputs.report_constraints,
    }
    for key, value in replacements.items():
        prompt = prompt.replace(f"{{{{{key}}}}}", value)
    return prompt


def generate_analyser_report(
    session: LabratSessionState,
    *,
    labrat_settings: LabratSettings | None = None,
    provider_settings: ProviderSettings | None = None,
    chat_model: Any = None,
) -> ReportResult:
    try:
        settings = labrat_settings or load_labrat_settings()
        input_summary = build_analyser_input_summary(session)
        prompt = render_analyser_prompt(
            AnalyserPromptInputs(
                analyser_input_json=json.dumps(
                    input_summary,
                    ensure_ascii=False,
                    default=str,
                ),
                report_constraints=REPORT_CONSTRAINTS,
            ),
            prompt_path=_resolve_analyser_prompt_path(settings),
        )
        chat = chat_model or _build_chat(settings, provider_settings)
        config = langsmith_runnable_config(
            settings,
            session_id=session.session_id,
            run_name="analyser",
            tags=["analyser"],
            metadata={"phase": session.status.phase},
        )
        response = _invoke_chat(chat, [HumanMessage(content=prompt)], config)
        content = (
            message_content_text(response.content)
            if isinstance(response, AIMessage)
            else str(response)
        )
        return ReportResult(
            success=True,
            content=content,
            input_summary=input_summary,
        )
    except Exception as error:
        return ReportResult(success=False, error=str(error))


def _build_chat(
    labrat_settings: LabratSettings,
    provider_settings: ProviderSettings | None,
) -> Any:
    resolved_provider_settings = provider_settings or load_provider_settings(
        labrat_settings.project_root
    )
    configure_langsmith_environment(labrat_settings)
    return build_chat_model(
        settings=resolved_provider_settings,
        llm_settings=labrat_settings.analyser_llm,
    )


def _resolve_analyser_prompt_path(settings: LabratSettings) -> Path | None:
    prompt_path = settings.analyser_llm.prompt_path
    if prompt_path is None:
        return None

    default_settings_path = settings.project_root / "prompts" / "labrat_analyser.md"
    if prompt_path == default_settings_path and not prompt_path.exists():
        return DEFAULT_ANALYSER_PROMPT_PATH
    return prompt_path


def _invoke_chat(chat: Any, messages: list[HumanMessage], config: Any) -> Any:
    sync_invoke = getattr(chat, "invoke", None)
    if callable(sync_invoke):
        return sync_invoke(messages, config=config)

    async_invoke = getattr(chat, "ainvoke", None)
    if callable(async_invoke):
        result = async_invoke(messages, config=config)
        if inspect.isawaitable(result):
            return asyncio.run(cast(Coroutine[Any, Any, Any], result))

    raise TypeError("analyser chat model must expose invoke or ainvoke")
