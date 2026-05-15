from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence

from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    CoreSession,
    Scene,
    SourceReference,
    TakeResult,
)
from storylab.rag_lab.rehearsal import RehearsalService
from storylab.rag_lab.run_logger import save_experiment_log
from storylab.rag_lab.take_manager import TakeManager


class RehearsalRunner(Protocol):
    def generate_pre_read_query(
        self, 
        actor: ActorConfig, 
        scene: Scene
    ) -> Any: ...

    def retrieve_rehearsal_fragments(
        self,
        actor: ActorConfig,
        query_plan: Any,
        top_k: int | None = None,
    ) -> list[Any]: ...

    def generate_post_read_instruction(
        self,
        actor: ActorConfig,
        scene: Scene,
        fragments: list[Any],
    ) -> ActorRehearsalInstruction: ...


class TakeRunner(Protocol):
    def run_take(
        self,
        actors: list[ActorConfig],
        instructions: list[ActorRehearsalInstruction],
        scene: Scene,
        max_turns: int,
        actor_llm_settings: dict[str, Any] | None = None,
        director_instruction: str = "",
    ) -> TakeResult: ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _scene_text(scene: Scene) -> str:
    return scene.description or scene.premise or scene.stage_description or ""


def _first_source(
    instruction: ActorRehearsalInstruction,
) -> SourceReference | None:
    return instruction.supporting_sources[0] if instruction.supporting_sources else None


def _instruction_actor_id(instruction: ActorRehearsalInstruction) -> str | None:
    first_source = _first_source(instruction)
    return first_source.actor_id if first_source is not None else None


class SessionService:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        rehearsal_service: RehearsalRunner | None = None,
        take_manager: TakeRunner | None = None,
        runs_dir: Path | str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.rehearsal_service: RehearsalRunner = (
            rehearsal_service
            if rehearsal_service is not None
            else RehearsalService(settings=self.settings)
        )
        self.take_manager: TakeRunner = (
            take_manager
            if take_manager is not None
            else TakeManager(actor_service=ActorService(settings=self.settings))
        )
        self.runs_dir = Path(runs_dir) if runs_dir is not None else self.settings.runs_dir

    def create_from_json_file(self, path: Path | str) -> CoreSession:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("runtime session seed must be a JSON object")
        if "scene" not in payload:
            raise ValueError("scene is required")
        if not payload.get("actors"):
            raise ValueError("at least one actor is required")

        now = _utc_now()
        session = CoreSession.model_validate(
            {
                **payload,
                "status": "draft",
                "created_at": payload.get("created_at") or now,
                "updated_at": payload.get("updated_at") or now,
            }
        )
        return session

    def start_rehearsal(self, session: CoreSession) -> CoreSession:
        instructions: list[ActorRehearsalInstruction] = []
        for actor in session.actors:
            query_plan = self.rehearsal_service.generate_pre_read_query(
                actor,
                session.scene,
            )
            fragments = self.rehearsal_service.retrieve_rehearsal_fragments(
                actor,
                query_plan,
                top_k=session.rehearsal_top_k,
            )
            instructions.append(
                self.rehearsal_service.generate_post_read_instruction(
                    actor,
                    session.scene,
                    fragments,
                )
            )

        session.rehearsal_instructions = instructions
        self._clear_latest_take(session)
        session.status = "ready"
        session.updated_at = _utc_now()
        return session

    def save_rehearsal(self, session: CoreSession) -> CoreSession:
        instructions_by_actor = self._instructions_by_actor(session)
        paths: list[str] = []
        for actor in session.actors:
            instruction = instructions_by_actor[actor.actor_id]
            path = save_experiment_log(
                self._build_rehearsal_log_payload(session, actor, instruction),
                runs_dir=self.runs_dir / "rehearsal_post_read",
            )
            paths.append(str(path))
        session.rehearsal_save_paths = paths
        session.updated_at = _utc_now()
        return session

    def load_rehearsal(
        self,
        paths: Sequence[Path | str],
        session: CoreSession | None = None,
    ) -> CoreSession:
        if not paths:
            raise ValueError("at least one rehearsal save path is required")

        loaded = [self._load_rehearsal_log(path) for path in paths]
        scene = loaded[0]["scene"]
        actors = [item["actor"] for item in loaded]
        instructions = [item["instruction"] for item in loaded]
        target = session or CoreSession(
            session_id=f"{scene.scene_id}-runtime-session",
            scene=scene,
            actors=actors,
            created_at=_utc_now(),
        )
        target.scene = scene
        target.actors = actors
        target.rehearsal_instructions = instructions
        target.rehearsal_save_paths = [str(Path(path)) for path in paths]
        self._clear_latest_take(target)
        target.status = "ready"
        target.updated_at = _utc_now()
        return target

    def run_take(
        self,
        session: CoreSession,
        director_instruction: str,
        max_turns: int | None = None,
    ) -> CoreSession:
        instructions = [
            self._instructions_by_actor(session)[actor.actor_id]
            for actor in session.actors
        ]
        resolved_max_turns = (
            max_turns if max_turns is not None else session.default_max_turns
        )
        if resolved_max_turns is None or resolved_max_turns <= 0:
            raise ValueError("max_turns must be greater than zero")

        actor_llm_settings = {
            actor.actor_id: actor.llm_settings
            for actor in session.actors
            if actor.llm_settings is not None
        }
        take_result = self.take_manager.run_take(
            actors=session.actors,
            instructions=instructions,
            scene=session.scene,
            max_turns=resolved_max_turns,
            actor_llm_settings=actor_llm_settings,
            director_instruction=director_instruction,
        )
        session.latest_take_result = take_result
        session.latest_director_instruction = director_instruction
        session.status = "take_completed"
        session.updated_at = _utc_now()
        return session

    @staticmethod
    def _clear_latest_take(session: CoreSession) -> None:
        session.latest_take_result = None
        session.latest_director_instruction = ""

    def _instructions_by_actor(
        self,
        session: CoreSession,
    ) -> dict[str, ActorRehearsalInstruction]:
        if len(session.rehearsal_instructions) != len(session.actors):
            raise ValueError("one rehearsal instruction per actor is required")
        instructions_by_actor: dict[str, ActorRehearsalInstruction] = {}
        for instruction in session.rehearsal_instructions:
            actor_id = _instruction_actor_id(instruction)
            if actor_id is None:
                raise ValueError("rehearsal instructions must preserve actor ids")
            instructions_by_actor[actor_id] = instruction
        actor_ids = {actor.actor_id for actor in session.actors}
        if set(instructions_by_actor) != actor_ids:
            raise ValueError("one rehearsal instruction per actor is required")
        return instructions_by_actor

    @staticmethod
    def _build_rehearsal_log_payload(
        session: CoreSession,
        actor: ActorConfig,
        instruction: ActorRehearsalInstruction,
    ) -> dict[str, Any]:
        return {
            "run_type": "rehearsal_post_read",
            "post_read_info": {
                "input": {
                    "mode": "runtime_session",
                    "session_id": session.session_id,
                    "character_name": actor.character_name,
                    "based_on_character": actor.based_on_character,
                    "actor_id": actor.actor_id,
                    "source_corpus_id": actor.source_corpus_id,
                    "scene_id": session.scene.scene_id,
                    "scene": _scene_text(session.scene),
                }
            },
            "instruction": instruction,
        }

    @staticmethod
    def _load_rehearsal_log(path: Path | str) -> dict[str, Any]:
        log_path = Path(path)
        payload = json.loads(log_path.read_text(encoding="utf-8"))
        if payload.get("run_type") != "rehearsal_post_read":
            raise ValueError("rehearsal save must have run_type rehearsal_post_read")
        input_info = payload.get("post_read_info", {}).get("input", {})
        if not isinstance(input_info, dict):
            raise ValueError("rehearsal save input must be an object")
        instruction_payload = payload.get("instruction")
        if not isinstance(instruction_payload, dict):
            raise ValueError("rehearsal save must contain an instruction")
        instruction = ActorRehearsalInstruction.model_validate(instruction_payload)
        first_source = _first_source(instruction)
        actor_id = input_info.get("actor_id") or (
            first_source.actor_id if first_source is not None else None
        )
        source_corpus_id = input_info.get("source_corpus_id") or (
            first_source.corpus_id if first_source is not None else None
        )
        character_name = input_info.get("character_name")
        if not actor_id or not source_corpus_id or not character_name:
            raise ValueError("rehearsal save is missing actor metadata")
        scene_text = input_info.get("scene") or ""
        return {
            "actor": ActorConfig(
                actor_id=str(actor_id),
                character_name=str(character_name),
                based_on_character=str(
                    input_info.get("based_on_character") or character_name
                ),
                source_corpus_id=str(source_corpus_id),
            ),
            "scene": Scene(
                scene_id=str(input_info.get("scene_id") or "runtime-scene"),
                description=str(scene_text),
            ),
            "instruction": instruction,
        }
