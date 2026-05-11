from __future__ import annotations

from storylab.rag_lab.corpus_cleaner import clean_corpus_text


def test_cleaner_strips_gutenberg_header_footer_and_normalizes_crlf():
    raw = (
        "\ufeffThe Project Gutenberg eBook of Example\r\n"
        "\r\n"
        "License header text\r\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***\r\n"
        "\r\n"
        "THE EXAMPLE\r\n"
        "\r\n"
        "This is a hard-wrapped line from Gutenberg\r\n"
        "that should become one paragraph after cleaning.\r\n"
        "\r\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***\r\n"
        "\r\n"
        "License footer text\r\n"
    )

    cleaned = clean_corpus_text(raw)

    assert cleaned.startswith("THE EXAMPLE")
    assert "License header text" not in cleaned
    assert "License footer text" not in cleaned
    assert "\r" not in cleaned
    assert (
        "This is a hard-wrapped line from Gutenberg that should become one paragraph"
        in cleaned
    )


def test_cleaner_accepts_common_start_marker_variant():
    raw = (
        "metadata\n"
        "*** START OF THIS PROJECT GUTENBERG E-TEXT EXAMPLE ***\n\n"
        "First line\n"
        "continues here.\n"
    )

    assert clean_corpus_text(raw).startswith("First line continues here.")
