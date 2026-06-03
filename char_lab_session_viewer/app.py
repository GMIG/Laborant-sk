from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from char_lab.config import load_settings
from char_lab.runtime_logging import (
    add_log_level_argument,
    configure_runtime_logging,
    log_config_ready,
)
from char_lab_session_viewer.session_page import render_session_page


DEFAULT_APP_LOG_LEVEL = "INFO"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    add_log_level_argument(parser)
    parser.set_defaults(log_level=DEFAULT_APP_LOG_LEVEL)
    args, _ = parser.parse_known_args(argv)
    return args


def main() -> None:
    configure_runtime_logging(parse_args().log_level)
    settings = load_settings()
    log_config_ready(settings)
    st.set_page_config(page_title="Char Lab Session Viewer", layout="wide")
    render_session_page(settings=settings)


if __name__ == "__main__":
    main()
