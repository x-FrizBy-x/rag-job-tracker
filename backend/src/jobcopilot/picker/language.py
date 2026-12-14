"""Detect whether a job posting is written in German or English.

A stopword count is enough for this two-way decision, and it is deterministic and
explainable. The CV is sent in the posting's language.
"""

import re

from pydantic import BaseModel

from jobcopilot.models import Language

_GERMAN = frozenset(
    """
    der die das und ist ein eine einen einem einer zu mit für von im in den dem des auf
    als auch wir sie du ihr ihre unser unsere uns nicht oder bei sich werden wird sind
    über aus nach kenntnisse erfahrung aufgaben profil bieten deine dein dich dir
    """.split()
)
_ENGLISH = frozenset(
    """
    the and of to a an in is are for with on as be by at from you your we our us
    will this that or have has experience requirements responsibilities about who what
    """.split()
)
_WORD = re.compile(r"[a-zäöüß]+")


class LanguageGuess(BaseModel):
    language: Language
    german_hits: int
    english_hits: int

    @property
    def reason(self) -> str:
        return (
            f"posting reads as {self.language.value.upper()} "
            f"({self.german_hits} German vs {self.english_hits} English stopwords)"
        )


def detect_language(text: str) -> LanguageGuess:
    words = _WORD.findall(text.lower())
    german = sum(word in _GERMAN for word in words)
    english = sum(word in _ENGLISH for word in words)
    # Umlauts and ß are strong German signals that stopwords can miss in short texts.
    german += sum(ch in "äöüß" for ch in text.lower()) // 3
    language = Language.DE if german > english else Language.EN
    return LanguageGuess(language=language, german_hits=german, english_hits=english)
