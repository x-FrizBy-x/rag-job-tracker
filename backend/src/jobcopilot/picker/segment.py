"""Split a job description into short, self-contained segments for retrieval.

Embedding a whole posting as one vector blurs the requirements together. Splitting it
into bullets and paragraphs lets each requirement find its own evidence.
"""

import re

_BULLET = re.compile(r"^\s*(?:[-*\u2022\u00b7\u25aa\u25e6\u2013]|\d+[.)])\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _is_heading(line: str) -> bool:
    if line.endswith(":"):
        return True
    return len(line) < 40 and len(line.split()) <= 5 and not line.endswith((".", "!", "?"))


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        if current and len(current) + len(sentence) + 1 > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return parts


def segment_job_description(text: str, *, min_words: int = 3, max_chars: int = 400) -> list[str]:
    """Return requirement-sized segments. Headings are prefixed to the lines below them.

    A heading that never gets a body (e.g. a one-line posting) becomes a segment itself.
    """
    segments: list[str] = []
    heading = ""
    heading_used = True
    paragraph: list[str] = []

    def flush() -> None:
        nonlocal heading_used
        if paragraph:
            body = " ".join(paragraph)
            for part in _split_long(body, max_chars):
                segments.append(f"{heading} {part}".strip() if heading else part)
            paragraph.clear()
            heading_used = True

    def set_heading(new_heading: str) -> None:
        nonlocal heading, heading_used
        if not heading_used:
            segments.append(heading)
        heading, heading_used = new_heading, False

    lines = [line.strip() for line in text.splitlines()]
    for index, line in enumerate(lines):
        if not line:
            flush()
            continue
        if _BULLET.match(line):
            flush()
            paragraph.append(_BULLET.sub("", line))
            flush()
            continue
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        continues = next_line[:1].islower()  # a wrapped sentence, not a heading
        explicit = line.endswith(":") and len(line) < 60
        if explicit or (not paragraph and not continues and _is_heading(line)):
            flush()
            set_heading(line.rstrip(":").strip())
            continue
        paragraph.append(line)
    flush()
    set_heading("")

    return [s for s in segments if len(s.split()) >= min_words]
