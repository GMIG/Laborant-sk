from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import pytest
from lab_core.config import ProviderSettings
from lab_core.models import LLMSettings
from langchain_core.messages import AIMessage, HumanMessage
from labrat_sk.models import LabratSessionState, WorkflowCommand
from labrat_sk.planner import (
    PLANNER_TOOL_SCHEMAS,
    PlannerPromptInputs,
    build_planner_client,
    planner_tool_definitions,
    render_planner_prompt,
)
from labrat_sk.settings import LabratSettings


def test_render_planner_prompt_fills_all_dynamic_inputs(tmp_path: Path) -> None:
    template_path = tmp_path / "planner.md"
    template_path.write_text(
        "\n".join(
            [
                "{{CURRENT_WORKFLOW_STATE_JSON}}",
                "{{DOMAIN_MANIFEST_JSON}}",
                "{{STATISTIC_FUNCTIONS_JSON}}",
                "{{AVAILABLE_PLANNER_TOOLS_JSON}}",
                "{{RECENT_CHAT_HISTORY}}",
                "{{LATEST_USER_MESSAGE_OR_COMMAND}}",
                "{{LATEST_TOOL_RESULTS_JSON}}",
            ]
        ),
        encoding="utf-8",
    )
    inputs = PlannerPromptInputs(
        current_workflow_state_json='{"phase": "new"}',
        domain_manifest_json='{"domain_id": "toy_math_domain"}',
        statistic_functions_json='[{"name": "boolean_rate_by_condition"}]',
        available_planner_tools_json='[{"name": "read_domain"}]',
        recent_chat_history="User: Does wording matter?",
        latest_user_message_or_command="Generate a script",
        latest_tool_results_json='[{"tool": "read_domain"}]',
    )

    prompt = render_planner_prompt(inputs, prompt_path=template_path)

    assert '{"phase": "new"}' in prompt
    assert '{"domain_id": "toy_math_domain"}' in prompt
    assert '[{"name": "boolean_rate_by_condition"}]' in prompt
    assert '[{"name": "read_domain"}]' in prompt
    assert "User: Does wording matter?" in prompt
    assert "Generate a script" in prompt
    assert '[{"tool": "read_domain"}]' in prompt
    assert "{{" not in prompt


def test_default_rendered_prompt_mentions_active_simplified_tools_only() -> None:
    tool_json = json.dumps(planner_tool_definitions(), sort_keys=True)
    prompt = render_planner_prompt(
        PlannerPromptInputs(
            current_workflow_state_json="{}",
            domain_manifest_json="{}",
            statistic_functions_json="[]",
            available_planner_tools_json=tool_json,
            recent_chat_history="",
            latest_user_message_or_command="",
            latest_tool_results_json="[]",
        )
    )

    assert "resolve_experiment_design" in prompt
    assert "save_script" in prompt
    assert '"check_script"' not in tool_json
    assert '"generate_script"' not in tool_json


def test_default_rendered_prompt_guides_execution_error_revisions() -> None:
    prompt = render_planner_prompt(
        PlannerPromptInputs(
            current_workflow_state_json=(
                '{"latest_execution_result":{"success":false,"error":"boom"}}'
            ),
            domain_manifest_json="{}",
            statistic_functions_json="[]",
            available_planner_tools_json="[]",
            recent_chat_history="assistant: boom",
            latest_user_message_or_command="fix it",
            latest_tool_results_json="[]",
        )
    )

    assert "latest_execution_result.error" in prompt
    assert "save_script" in prompt
    assert "press Execute again" in prompt


def test_default_rendered_prompt_requires_probe_report_before_script() -> None:
    prompt = render_planner_prompt(
        PlannerPromptInputs(
            current_workflow_state_json="{}",
            domain_manifest_json="{}",
            statistic_functions_json="[]",
            available_planner_tools_json="[]",
            recent_chat_history="",
            latest_user_message_or_command="design an experiment",
            latest_tool_results_json="[]",
        )
    )

    assert "After `resolve_experiment_design` succeeds" in prompt
    assert "run probes for every runner and evaluator function" in prompt
    assert "Report the probe results to the user" in prompt
    assert "Wait for an explicit script-creation instruction" in prompt


def test_default_rendered_prompt_mentions_function_parameter_annotations() -> None:
    prompt = render_planner_prompt(
        PlannerPromptInputs(
            current_workflow_state_json="{}",
            domain_manifest_json="{}",
            statistic_functions_json="[]",
            available_planner_tools_json="[]",
            recent_chat_history="",
            latest_user_message_or_command="design an experiment",
            latest_tool_results_json="[]",
        )
    )

    assert "function-parameter annotations" in prompt
    assert "argument choices" in prompt


def test_default_rendered_prompt_requires_success_check_before_evaluation() -> None:
    prompt = render_planner_prompt(
        PlannerPromptInputs(
            current_workflow_state_json="{}",
            domain_manifest_json="{}",
            statistic_functions_json="[]",
            available_planner_tools_json="[]",
            recent_chat_history="",
            latest_user_message_or_command="Generate script",
            latest_tool_results_json="[]",
        )
    )

    assert "runner result has a `success` field" in prompt
    assert "check it before calling evaluator functions" in prompt
    assert "must not be appended to evaluator observations" in prompt


def test_default_rendered_prompt_requires_initial_domain_report() -> None:
    prompt = render_planner_prompt(
        PlannerPromptInputs(
            current_workflow_state_json='{"phase": "new"}',
            domain_manifest_json="{}",
            statistic_functions_json="[]",
            available_planner_tools_json="[]",
            recent_chat_history="",
            latest_user_message_or_command="start",
            latest_tool_results_json="[]",
        )
    )

    assert "After the first successful `read_domain` call" in prompt
    assert "briefly report the domain to the user" in prompt
    assert "function-parameter annotations usable as variables" in prompt


def test_default_rendered_prompt_directs_load_domain_command_to_read_domain() -> None:
    prompt = render_planner_prompt(
        PlannerPromptInputs(
            current_workflow_state_json='{"phase": "new"}',
            domain_manifest_json="{}",
            statistic_functions_json="[]",
            available_planner_tools_json='[{"name":"read_domain"}]',
            recent_chat_history="",
            latest_user_message_or_command="load_domain",
            latest_tool_results_json="[]",
        )
    )

    assert "If `LATEST_USER_MESSAGE_OR_COMMAND` is `load_domain`" in prompt
    assert "call `read_domain`" in prompt


def test_planner_tool_schema_registry_uses_simplified_tool_set() -> None:
    assert list(PLANNER_TOOL_SCHEMAS) == [
        "read_domain",
        "resolve_experiment_design",
        "run_probe_runner",
        "run_probe_evaluator",
        "save_script",
    ]


def test_planner_tool_definitions_include_json_schemas() -> None:
    definitions = planner_tool_definitions()

    assert [definition["name"] for definition in definitions] == [
        "read_domain",
        "resolve_experiment_design",
        "run_probe_runner",
        "run_probe_evaluator",
        "save_script",
    ]
    save_script = next(
        definition for definition in definitions if definition["name"] == "save_script"
    )
    assert save_script["description"]
    assert save_script["schema"]["properties"]["script"]["type"] == "string"
    assert "script" in save_script["schema"]["required"]


def test_resolve_experiment_design_schema_contains_merged_design_fields() -> None:
    schema = PLANNER_TOOL_SCHEMAS["resolve_experiment_design"].model_json_schema()

    assert schema["properties"]["selected_runner_name"]["type"] == "string"
    assert schema["properties"]["selected_evaluator_name"]["type"] == "string"
    assert "script_local_evaluator_rationale" in schema["properties"]
    assert "script_local_evaluator_helpers" in schema["properties"]
    assert (
        schema["properties"]["selected_independent_variable_name"]["type"]
        == "string"
    )
    assert "selected_statistic_function_name" in schema["properties"]
    assert "replicates_per_condition" in schema["required"]


def test_build_planner_client_binds_tools_and_invokes_chat(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeChat:
        def bind_tools(self, tools: object) -> FakeChat:
            captured["tools"] = tools
            return self

        def invoke(self, messages: object, config: object = None) -> AIMessage:
            captured["messages"] = messages
            captured["config"] = config
            return AIMessage(content="Planner response.")

    def fake_build_chat_model(
        *, settings: ProviderSettings, llm_settings: LLMSettings
    ) -> FakeChat:
        captured["settings"] = settings
        captured["llm_settings"] = llm_settings
        return FakeChat()

    monkeypatch.setattr("labrat_sk.planner.build_chat_model", fake_build_chat_model)

    labrat_settings = LabratSettings(
        project_root=tmp_path,
        planner_llm=LLMSettings(provider="openrouter", model="planner-model"),
    )
    client = build_planner_client(
        labrat_settings=labrat_settings,
        provider_settings=ProviderSettings(project_root=tmp_path),
    )
    message = client(
        {
            "messages": [],
            "session": LabratSessionState(session_id="session-1"),
            "command": WorkflowCommand(kind="chat", content="Hello"),
            "latest_tool_results": [],
        }
    )

    assert message.content == "Planner response."
    bound_tools = cast(list[dict[str, Any]], captured["tools"])
    assert [
        tool["function"]["name"]
        for tool in bound_tools
    ] == list(PLANNER_TOOL_SCHEMAS)
    assert "ReadDomainArgs" not in [
        tool["function"]["name"]
        for tool in bound_tools
    ]
    assert captured["llm_settings"] == labrat_settings.planner_llm
    messages = cast(list[HumanMessage], captured["messages"])
    rendered = messages[0].content
    assert "Hello" in rendered
    assert "{{AVAILABLE_PLANNER_TOOLS_JSON}}" not in rendered


def test_build_planner_client_configures_langsmith_environment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class FakeChat:
        def bind_tools(self, tools: object) -> FakeChat:
            return self

        def invoke(self, messages: object, config: object = None) -> AIMessage:
            return AIMessage(content="Planner response.")

    def fake_build_chat_model(
        *, settings: ProviderSettings, llm_settings: LLMSettings
    ) -> FakeChat:
        del settings, llm_settings
        return FakeChat()

    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    monkeypatch.setattr("labrat_sk.planner.build_chat_model", fake_build_chat_model)

    build_planner_client(
        labrat_settings=LabratSettings(
            project_root=tmp_path,
            planner_llm=LLMSettings(provider="openrouter", model="planner-model"),
            langsmith_enabled=True,
            langsmith_project_name="labrat-local",
        ),
        provider_settings=ProviderSettings(project_root=tmp_path),
    )

    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "labrat-local"


def test_build_planner_client_requires_tool_capable_chat(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class ChatWithoutTools:
        def invoke(self, messages: object, config: object = None) -> AIMessage:
            return AIMessage(content="No tools.")

    def fake_build_chat_model(
        *,
        settings: ProviderSettings,
        llm_settings: LLMSettings,
    ) -> ChatWithoutTools:
        del settings, llm_settings
        return ChatWithoutTools()

    monkeypatch.setattr("labrat_sk.planner.build_chat_model", fake_build_chat_model)

    with pytest.raises(
        RuntimeError,
        match="Planner model must support native tool calling",
    ):
        build_planner_client(
            labrat_settings=LabratSettings(project_root=tmp_path),
            provider_settings=ProviderSettings(project_root=tmp_path),
        )
