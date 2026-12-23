"""Prompt for the short fit reason shown next to each ranked posting.

The model sees only the posting's title and company, the experience facts retrieval
matched strongly, and the requirements that matched worst. Weak matches are left out on
purpose: given five facts every time, the model stretched loose ones into "strong"
matches (CSS skills for a data-annotation job). Each fact is written fact-first with
labels: an unlabelled "requirement -> fact" line made the model cite the candidate's
own design-system fact as a missing requirement. It must not add experience the facts
don't state: the reason is a summary of retrieval, not a new claim.
"""

from collections.abc import Sequence

SYSTEM = """\
You explain in English how well a job posting fits a candidate, for the candidate.
Use ONLY the numbered candidate facts. Each one is experience the candidate HAS, shown \
with the posting requirement it matches. Never claim experience the facts don't state. \
Cite each fact you use by its number in brackets, like [2]. Gaps are posting \
requirements no fact covers well; never cite a number for a gap.
Write one or two plain sentences, at most 60 words: first the strongest match, then the \
biggest gap. If there are no matching facts, say plainly that the experience doesn't fit \
this job. Ignore gaps about benefits, perks or company descriptions. No preamble, no \
lists, no score."""


def build_user_prompt(
    *,
    title: str,
    company: str,
    score: float,
    cv_label: str,
    facts: Sequence[tuple[str, str]],
    gaps: Sequence[str],
) -> str:
    """`facts` are (requirement from the posting, matching candidate fact) pairs."""
    lines = [f"Job: {title} at {company}", f"Coverage score: {score:.2f} (CV: {cv_label})", ""]
    lines.append("Candidate facts that clearly match the posting:")
    if facts:
        for number, (requirement, fact) in enumerate(facts, start=1):
            lines.append(f"[{number}] Candidate has: {_clip(fact)}")
            lines.append(f"    Matches posting: {_clip(requirement)}")
    else:
        lines.append("(none)")
    lines += ["", "Gaps (posting requirements the candidate's facts cover worst):"]
    lines += [f"- {_clip(gap)}" for gap in gaps] or ["(none)"]
    return "\n".join(lines)


def _clip(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
