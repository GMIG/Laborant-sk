from __future__ import annotations

from collections.abc import Callable
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from storylab.rag_lab.actor_service import ActorService
from storylab.rag_lab.config import Settings, load_settings
from storylab.rag_lab.models import (
    ActorConfig,
    ActorRehearsalInstruction,
    CoreSession,
    RecentDialogueEntry,
    Scene,
    SessionStatus,
    TakeResult,
)
from storylab.rag_lab.rehearsal import RehearsalService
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
        on_turn: Callable[[RecentDialogueEntry], None] | None = None,
    ) -> TakeResult: ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _filename_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _filename_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "session"


def _instruction_actor_id(instruction: ActorRehearsalInstruction) -> str | None:
    if not instruction.supporting_sources:
        return None
    return instruction.supporting_sources[0].actor_id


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

    def create_from_json_file(
        self,
        path: Path | str,
        *,
        phase: SessionStatus,
    ) -> CoreSession:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("session file must be a JSON object")
        if "status" not in payload:
            raise ValueError("status is required")
        if "scene" not in payload:
            raise ValueError("scene is required")
        if not payload.get("actors"):
            raise ValueError("at least one actor is required")

        session = CoreSession.model_validate(payload)
        if session.status != phase:
            raise ValueError(f"session status must be {phase}")
        if phase == "ready":
            self._instructions_by_actor(session)
        return session

    def save_to_json_file(
        self,
        session: CoreSession,
        path: Path | str | None = None,
    ) -> Path:
        output_path = Path(path) if path is not None else self._default_save_path(session)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                session.model_dump(mode="json"),
                indent=2,
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )
        return output_path

    def _default_save_path(self, session: CoreSession) -> Path:
        suffix = "take" if session.status == "take_completed" else session.status
        filename = (
            f"{_filename_timestamp()}_"
            f"{_filename_part(session.session_id)}_"
            f"{suffix}.json"
        )
        return self.runs_dir / "sessions" / filename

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

    def run_take(
        self,
        session: CoreSession,
        director_instruction: str,
        max_turns: int | None = None,
        on_turn: Callable[[RecentDialogueEntry], None] | None = None,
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
            on_turn=on_turn,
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
