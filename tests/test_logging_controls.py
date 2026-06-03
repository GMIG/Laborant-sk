from char_lab_session_viewer.app import parse_args as parse_session_viewer_app_args
from char_lab_streamlit.app import parse_args as parse_app_args
from scripts.ingest_corpus import parse_args as parse_ingest_args
from scripts.run_experiment import parse_args as parse_experiment_args
from scripts.run_producer_agent import parse_args as parse_producer_args
from scripts.run_session import parse_args as parse_session_args


def test_all_entrypoints_default_to_warning_logging() -> None:
    assert (
        parse_ingest_args(["--source", "source.txt", "--title", "Title"]).log_level
        == "WARNING"
    )
    assert (
        parse_experiment_args(["generate_turn", "--input", "input.json"]).log_level
        == "WARNING"
    )
    assert (
        parse_session_args(
            ["start_rehearsal_from_draft", "--input", "session.json"]
        ).log_level
        == "WARNING"
    )
    assert parse_producer_args([]).log_level == "WARNING"
    assert parse_app_args([]).log_level == "WARNING"


def test_session_viewer_app_defaults_to_info_logging() -> None:
    assert parse_session_viewer_app_args([]).log_level == "INFO"


def test_all_entrypoints_accept_info_logging() -> None:
    assert (
        parse_ingest_args(
            ["--source", "source.txt", "--title", "Title", "--log-level", "INFO"]
        ).log_level
        == "INFO"
    )
    assert (
        parse_experiment_args(
            ["generate_turn", "--input", "input.json", "--log-level", "INFO"]
        ).log_level
        == "INFO"
    )
    assert (
        parse_session_args(
            [
                "start_rehearsal_from_draft",
                "--input",
                "session.json",
                "--log-level",
                "INFO",
            ]
        ).log_level
        == "INFO"
    )
    assert parse_producer_args(["--log-level", "INFO"]).log_level == "INFO"
    assert parse_app_args(["--log-level", "INFO"]).log_level == "INFO"
    assert parse_session_viewer_app_args(["--log-level", "DEBUG"]).log_level == "DEBUG"
