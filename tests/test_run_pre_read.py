from __future__ import annotations

from scripts.run_pre_read import (
    build_pre_read_query_info,
    build_pre_read_query_log_payload,
    build_pre_read_query_experiment,
    default_pre_read_runs_dir,
    query_output,
)
from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import LLMSettings


def _assert_logged_llm(
    payload: dict,
    *,
    model: str | None,
    temperature: float | None,
    max_tokens: int | None,
    prompt_path,
    reasoning: dict | None = None,
) -> None:
    assert payload["llm"] == {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "prompt_path": str(prompt_path),
        "reasoning": reasoning,
    }


def _settings(tmp_path):
    return Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key",
        rehearsal_pre_read=LLMSettings(
            model="query-model",
            temperature=0,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "rehearsal_pre_read_query.md",
        ),
    )


def _write_default_prompt(tmp_path):
    prompt_path = tmp_path / "prompts" / "rehearsal_pre_read_query.md"
    prompt_path.parent.mkdir(parents=True)
    prompt_path.write_text("SYSTEM PROMPT", encoding="utf-8")
    return prompt_path


def _install_query_chat(monkeypatch, character_name="Olenka"):
    raw_response = (
        '{"queries": ['
        '{"selected_category": "relationships", "why_this_category": "first", '
        f'"query": "{character_name} relationships pressure"}}, '
        '{"selected_category": "objective_or_need", "why_this_category": "second", '
        f'"query": "{character_name} wants protects"}}, '
        '{"selected_category": "obstacle_or_pressure", "why_this_category": "third", '
        f'"query": "{character_name} pressure obstacle"}}'
        "]}"
    )

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            pass

        def invoke(self, messages: object) -> object:
            class Response:
                content = raw_response

            return Response()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)


def test_pre_read_query_experiment_returns_json_ready_query_plan(tmp_path, monkeypatch):
    _write_default_prompt(tmp_path)
    _install_query_chat(monkeypatch)
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=tmp_path / "corpora",
        runs_dir=tmp_path / "runs",
        openrouter_api_key="test-key",
        rehearsal_pre_read=LLMSettings(
            model="query-model",
            temperature=0,
            max_tokens=800,
            prompt_path=tmp_path / "prompts" / "rehearsal_pre_read_query.md",
        ),
    )

    query_plan = build_pre_read_query_experiment(
        character_name="Actor Olenka",
        based_on_character="Olenka",
        scene_text="Olenka is asked to speak for herself after years of echoing others.",
        settings=settings,
    )
    output = query_output(query_plan, "Actor Olenka", "Olenka")

    assert output["scene_character_name"] == "Actor Olenka"
    assert output["based_on_character_name"] == "Olenka"
    assert len(output["queries"]) == settings.rehearsal_pre_read_query_count
    assert all("Olenka" in item["query"] for item in output["queries"])
    assert all("Actor Olenka" not in item["query"] for item in output["queries"])
    assert "merged_query" not in output


def test_pre_read_query_log_payload_records_maximum_experiment_data(
    tmp_path, monkeypatch
):
    _write_default_prompt(tmp_path)
    _install_query_chat(monkeypatch)
    settings = _settings(tmp_path)
    query_plan = build_pre_read_query_experiment(
        character_name="Actor Olenka",
        based_on_character="Olenka",
        scene_text="Olenka is asked to speak for herself.",
        settings=settings,
    )
    pre_read_info = build_pre_read_query_info(
        character_name="Actor Olenka",
        based_on_character="Olenka",
        scene_text="Olenka is asked to speak for herself.",
        actor_id=query_plan.actor_id,
        source_corpus_id=query_plan.source_corpus_id,
        scene_id=query_plan.scene_id,
        settings=settings,
        llm_settings=settings.rehearsal_pre_read,
    )
    payload = build_pre_read_query_log_payload(
        pre_read_info=pre_read_info,
        query_plan=query_plan,
    )

    assert (
        default_pre_read_runs_dir(settings) == tmp_path / "runs" / "rehearsal_pre_read"
    )
    assert payload["run_type"] == "rehearsal_pre_read_query"
    assert (
        payload["pre_read_info"]["input"]["scene_character_name"] == "Actor Olenka"
    )
    assert payload["pre_read_info"]["input"]["based_on_character_name"] == "Olenka"
    assert payload["query_plan"] == query_plan
    assert "queries" not in payload
    assert "merged_query" not in payload
    assert "raw_response" not in payload
    assert payload["query_plan"].items == query_plan.items
    _assert_logged_llm(
        payload["pre_read_info"],
        model="query-model",
        temperature=0,
        max_tokens=800,
        prompt_path=tmp_path / "prompts" / "rehearsal_pre_read_query.md",
    )
    assert payload["pre_read_info"]["provider"]["openrouter_base_url"] == (
        settings.openrouter_base_url
    )
    assert (
        payload["pre_read_info"]["configuration"]["rehearsal_pre_read_query_count"]
        == settings.rehearsal_pre_read_query_count
    )
