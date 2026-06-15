from __future__ import annotations

import asyncio
import json
import inspect
from collections.abc import Callable, Coroutine, Mapping
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from lab_core.config import ProviderSettings, load_provider_settings
from lab_core.llm.client import build_chat_model
from lab_core.llm.content import message_content_text
from labrat_sk.models import (
    ExperimentDesign,
    LabratSessionState,
    ManifestScalar,
    PlannerToolName,
    WorkflowCommand,
)
from labrat_sk.settings import LabratSettings, load_labrat_settings
from labrat_sk.statistics import statistic_functions_for_prompt
from labrat_sk.tracing import configure_langsmith_environment, langsmith_runnable_config


DEFAULT_PLANNER_PROMPT_PATH = (
    Path(__file__).resolve().parents[4] / "prompts" / "labrat_planner_stage3.md"
)


class PlannerPromptInputs(BaseModel):
    current_workflow_state_json: str
    domain_manifest_json: str
    statistic_functions_json: str
    available_planner_tools_json: str
    recent_chat_history: str
    latest_user_message_or_command: str
    latest_tool_results_json: str


class ReadDomainArgs(BaseModel):
    reason: str = ""


class ResolveExperimentDesignArgs(ExperimentDesign):
    pass


class RunProbeRunnerArgs(BaseModel):
    runner_name: str
    inputs: dict[str, Any]
    rationale: str = ""


class RunProbeEvaluatorArgs(BaseModel):
    evaluator_name: str
    runner_output: ManifestScalar | dict | list | None = None
    use_latest_runner_probe: bool = True
    rationale: str = ""


class SaveScriptArgs(BaseModel):
    script: str
    rationale: str = ""


PLANNER_TOOL_SCHEMAS: dict[PlannerToolName, type[BaseModel]] = {
    "read_domain": ReadDomainArgs,
    "resolve_experiment_design": ResolveExperimentDesignArgs,
    "run_probe_runner": RunProbeRunnerArgs,
    "run_probe_evaluator": RunProbeEvaluatorArgs,
    "save_script": SaveScriptArgs,
}


_TOOL_DESCRIPTIONS: dict[PlannerToolName, str] = {
    "read_domain": "Load or reload the hardwired domain manifest.",
    "resolve_experiment_design": (
        "Validate and store one complete experiment design."
    ),
    "run_probe_runner": (
        "Run an approved domain runner with fully initialized explicit inputs."
    ),
    "run_probe_evaluator": (
        "Run an approved evaluator on explicit or latest runner output."
    ),
    "save_script": "Save a Planner-authored script and run internal checks.",
}


def render_planner_prompt(
    inputs: PlannerPromptInputs,
    *,
    prompt_path: Path | None = None,
) -> str:
    path = prompt_path or DEFAULT_PLANNER_PROMPT_PATH
    prompt = path.read_text(encoding="utf-8")
    replacements = {
        "CURRENT_WORKFLOW_STATE_JSON": inputs.current_workflow_state_json,
        "DOMAIN_MANIFEST_JSON": inputs.domain_manifest_json,
        "STATISTIC_FUNCTIONS_JSON": inputs.statistic_functions_json,
        "AVAILABLE_PLANNER_TOOLS_JSON": inputs.available_planner_tools_json,
        "RECENT_CHAT_HISTORY": inputs.recent_chat_history,
        "LATEST_USER_MESSAGE_OR_COMMAND": inputs.latest_user_message_or_command,
        "LATEST_TOOL_RESULTS_JSON": inputs.latest_tool_results_json,
    }
    for key, value in replacements.items():
        prompt = prompt.replace(f"{{{{{key}}}}}", value)
    return prompt


def planner_tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "description": _TOOL_DESCRIPTIONS[name],
            "schema": schema.model_json_schema(),
        }
        for name, schema in PLANNER_TOOL_SCHEMAS.items()
    ]


def native_planner_tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": _TOOL_DESCRIPTIONS[name],
                "parameters": schema.model_json_schema(),
            },
        }
        for name, schema in PLANNER_TOOL_SCHEMAS.items()
    ]


PlannerClient = Callable[[Mapping[str, Any]], AIMessage]


def build_planner_client(
    *,
    labrat_settings: LabratSettings | None = None,
    provider_settings: ProviderSettings | None = None,
) -> PlannerClient:
    resolved_labrat_settings = labrat_settings or load_labrat_settings()
    resolved_provider_settings = provider_settings or load_provider_settings(
        resolved_labrat_settings.project_root
    )
    configure_langsmith_environment(resolved_labrat_settings)
    chat = build_chat_model(
        settings=resolved_provider_settings,
        llm_settings=resolved_labrat_settings.planner_llm,
    )
    bind_tools = getattr(chat, "bind_tools", None)
    if not callable(bind_tools):
        raise RuntimeError("Planner model must support native tool calling")
    chat = bind_tools(native_planner_tool_definitions())

    def invoke(state: Mapping[str, Any]) -> AIMessage:
        session = _session_from_state(state)
        prompt = render_planner_prompt(
            _prompt_inputs_from_state(state, session),
            prompt_path=resolved_labrat_settings.planner_llm.prompt_path,
        )
        config = langsmith_runnable_config(
            resolved_labrat_settings,
            session_id=session.session_id,
            run_name="planner",
            tags=["planner"],
            metadata={"phase": session.status.phase},
        )
        response = _invoke_chat(chat, [HumanMessage(content=prompt)], config)
        if isinstance(response, AIMessage):
            return response
        return AIMessage(
            content=message_content_text(getattr(response, "content", response))
        )

    return invoke


def _prompt_inputs_from_state(
    state: Mapping[str, Any],
    session: LabratSessionState,
) -> PlannerPromptInputs:
    command = state.get("command")
    latest_user_message = ""
    if isinstance(command, WorkflowCommand):
        latest_user_message = command.content or command.kind
    return PlannerPromptInputs(
        current_workflow_state_json=json.dumps(
            session.model_dump(mode="json", exclude={"domain_manifest"}),
            ensure_ascii=False,
        ),
        domain_manifest_json=json.dumps(
            (
                session.domain_manifest.model_dump(mode="json")
                if session.domain_manifest is not None
                else {}
            ),
            ensure_ascii=False,
        ),
        statistic_functions_json=json.dumps(
            statistic_functions_for_prompt(),
            ensure_ascii=False,
        ),
        available_planner_tools_json=json.dumps(
            planner_tool_definitions(),
            ensure_ascii=False,
        ),
        recent_chat_history=_recent_chat_history(session),
        latest_user_message_or_command=latest_user_message,
        latest_tool_results_json=json.dumps(
            state.get("latest_tool_results", []),
            ensure_ascii=False,
            default=str,
        ),
    )


def _session_from_state(state: Mapping[str, Any]) -> LabratSessionState:
    session = state.get("session")
    if not isinstance(session, LabratSessionState):
        raise TypeError("planner state must contain LabratSessionState")
    return session


def _recent_chat_history(session: LabratSessionState) -> str:
    return "\n".join(
        f"{message.role}: {message.content}" for message in session.chat_messages[-12:]
    )


def _invoke_chat(chat: Any, messages: list[HumanMessage], config: Any) -> Any:
    sync_invoke = getattr(chat, "invoke", None)
    if callable(sync_invoke):
        return sync_invoke(messages, config=config)
    async_invoke = getattr(chat, "ainvoke", None)
    if callable(async_invoke):
        result = async_invoke(messages, config=config)
        if inspect.isawaitable(result):
            return asyncio.run(cast(Coroutine[Any, Any, Any], result))
    raise TypeError("planner chat model must expose invoke or ainvoke")
