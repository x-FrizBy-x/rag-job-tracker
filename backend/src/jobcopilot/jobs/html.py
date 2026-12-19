"""Turn posting HTML into plain text the JD segmenter understands.

List items become "- " bullets and block elements become line breaks, so requirements
stay one per line after conversion.
"""

import re
from html.parser import HTMLParser

_BLOCK = frozenset(
    "p div br ul ol li h1 h2 h3 h4 h5 h6 tr table section article header footer "
    "blockquote pre hr dl dt dd".split()
)
_SKIP = frozenset({"script", "style", "noscript", "template"})
_WHITESPACE = re.compile(r"\s+")
_SPACES = re.compile(r"[ \t\r\f\v\u00a0]+")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0
        self._pre_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP:
            self._skip_depth += 1
            return
        if tag == "pre":
            self._pre_depth += 1
        if tag == "li":
            self.parts.append("\n- ")
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag == "pre":
            self._pre_depth = max(0, self._pre_depth - 1)
        if tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        # Outside <pre>, a newline in HTML source is just a space.
        self.parts.append(data if self._pre_depth else _WHITESPACE.sub(" ", data))


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    lines = [_SPACES.sub(" ", line).strip() for line in "".join(parser.parts).splitlines()]
    out: list[str] = []
    for line in lines:
        if line in {"", "-"}:
            if out and out[-1] != "":
                out.append("")
            continue
        out.append(line)
    # Consecutive bullets read better without blank lines between them.
    text = "\n".join(out).strip()
    return re.sub(r"(?m)^(- .*)\n\n(?=- )", r"\1\n", text)
