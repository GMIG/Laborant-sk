from __future__ import annotations

import logging

from lab_core.runtime_logging import (
    DEFAULT_LOG_LEVEL,
    LOG_LEVEL_CHOICES,
    LocalInvocationCallback,
    add_log_level_argument,
    configure_runtime_logging as configure_named_runtime_logging,
    duration_ms,
    invocation_config,
)

from char_lab.config import Settings


logger = logging.getLogger(__name__)


def configure_runtime_logging(log_level: str) -> None:
    configure_named_runtime_logging(
        log_level,
        logger_names=(
            "char_lab",
            "char_lab_streamlit",
            "char_lab_session_viewer",
        ),
    )


def log_config_ready(settings: Settings) -> None:
    logger.info(
        "config.ready pre_read_provider=openrouter pre_read_model=%s "
        "post_read_provider=openrouter post_read_model=%s "
        "actor_provider=%s actor_model=%s "
        "producer_provider=openrouter producer_model=%s "
        "embedding_model=%s runs_dir=%s openrouter_key_present=%s "
        "actor_rehearsals=%s retrievals=%s ingestions=%s",
        settings.rehearsal_pre_read.model or "none",
        settings.rehearsal_post_read.model or "none",
        settings.actor_turn.provider or "openrouter",
        settings.actor_turn.model or "none",
        settings.producer_agent.model or "none",
        settings.active_embedding_model,
        settings.runs_dir,
        settings.openrouter_api_key is not None,
        settings.max_concurrent_actor_rehearsals,
        settings.max_concurrent_retrievals,
        settings.max_concurrent_ingestions,
    )


__all__ = [
    "DEFAULT_LOG_LEVEL",
    "LOG_LEVEL_CHOICES",
    "LocalInvocationCallback",
    "add_log_level_argument",
    "configure_runtime_logging",
    "duration_ms",
    "invocation_config",
    "log_config_ready",
]
