from __future__ import annotations

import re

GUTENBERG_START_RE = re.compile(
    r"^\s*\*{3}\s*START OF\s+(?:(?:THE|THIS)\s+)?PROJECT GUTENBERG"
    r"(?:['â€™]S)?\s+(?:EBOOK|E-TEXT|ETEXT|TEXT)\b.*?\*{3}\s*$",
    re.IGNORECASE,
)
GUTENBERG_END_RE = re.compile(
    r"^\s*\*{3}\s*END OF\s+(?:(?:THE|THIS)\s+)?PROJECT GUTENBERG"
    r"(?:['â€™]S)?\s+(?:EBOOK|E-TEXT|ETEXT|TEXT)\b.*?\*{3}\s*$",
    re.IGNORECASE,
)


def clean_corpus_text(text: str) -> str:
    normalized = normalize_newlines(text)
    body = strip_gutenberg_boilerplate(normalized)
    body = unwrap_hard_wrapped_lines(body)
    return body.strip() + "\n"


def normalize_newlines(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def strip_gutenberg_boilerplate(text: str) -> str:
    lines = text.splitlines()
    start_index = _find_marker(lines, GUTENBERG_START_RE)
    if start_index is not None:
        lines = lines[start_index + 1 :]

    end_index = _find_marker(lines, GUTENBERG_END_RE)
    if end_index is not None:
        lines = lines[:end_index]

    return "\n".join(lines).strip()


def unwrap_hard_wrapped_lines(text: str) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)
    blocks = re.split(r"\n\s*\n+", text)
    cleaned_blocks: list[str] = []

    for block in blocks:
        raw_lines = [line.rstrip() for line in block.splitlines()]
        lines = [line.strip() for line in raw_lines if line.strip()]
        if not lines:
            continue

        if _should_preserve_line_breaks(raw_lines, lines):
            cleaned_blocks.append("\n".join(lines))
        else:
            cleaned_blocks.append(_join_wrapped_lines(lines))

    return "\n\n".join(cleaned_blocks)


def _find_marker(lines: list[str], pattern: re.Pattern[str]) -> int | None:
    for index, line in enumerate(lines):
        if pattern.match(line):
            return index
    return None


def _join_wrapped_lines(lines: list[str]) -> str:
    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _should_preserve_line_breaks(raw_lines: list[str], lines: list[str]) -> bool:
    if len(lines) <= 1:
        return True

    stripped_lengths = [len(line) for line in lines]
    average_length = sum(stripped_lengths) / len(stripped_lengths)
    short_line_ratio = sum(length <= 45 for length in stripped_lengths) / len(
        stripped_lengths
    )
    indented_ratio = sum(
        bool(re.match(r"^\s{2,}\S", line)) for line in raw_lines
    ) / len(raw_lines)
    uppercase_ratio = sum(_is_mostly_uppercase(line) for line in lines) / len(lines)
    terminal_punctuation_ratio = sum(
        bool(re.search(r"[.!?;:,]['â€\"]?$", line)) for line in lines
    ) / len(lines)

    if uppercase_ratio >= 0.7 and average_length <= 60:
        return True
    if indented_ratio >= 0.6 and average_length <= 70:
        return True
    if short_line_ratio >= 0.8 and terminal_punctuation_ratio <= 0.35:
        return True
    if all(_looks_like_list_line(line) for line in lines):
        return True
    return False


def _is_mostly_uppercase(line: str) -> bool:
    letters = [character for character in line if character.isalpha()]
    if not letters:
        return False
    uppercase = sum(character.isupper() for character in letters)
    return uppercase / len(letters) >= 0.8


def _looks_like_list_line(line: str) -> bool:
    if len(line) > 80:
        return False
    return bool(
        re.match(r"^(?:[-*â€¢]|\d+[.)]|[IVXLCDM]+[.)])\s+", line)
        or _is_mostly_uppercase(line)
    )
