"""Duplicate detection with embeddings.

The same job often shows up twice: reposted with a fresh id, listed in several cities,
re-listed by an agency, or with "(m/w/d)" swapped for "(f/m/d)". Two rules, on the
cosine similarity of the postings' bge-m3 embeddings:

* same company: the normalised titles must match and the similarity must reach
  `same_role`. Similarity alone is not enough here. On 300 real Arbeitnow postings,
  different roles at one company ("Operations Lead" vs "Business Operations Lead")
  reached 0.987 because they share the company boilerplate.
* different companies: near-identical text (>= `near_identical`), i.e. an agency
  re-posting the employer's ad. Unrelated postings sat at a median of 0.49 and a 99.9th
  percentile of 0.92 in the same sample.
"""

import re

from pydantic import BaseModel, Field

from jobcopilot.jobs.models import JobPosting

_LEGAL_FORMS = frozenset(
    "gmbh mbh ag se kg kgaa ug ohg gbr ev co inc ltd llc plc corp bv nv sa sas sarl".split()
)
# Gender markers in German titles: (m/w/d), (f/m/x), (all genders), m/f/d, ...
_GENDER = re.compile(
    r"\(\s*(?:[mwfdxi]\s*[/|,]\s*)+[mwfdxi]\s*\)|\b(?:[mwfdx]\s*/\s*){2,}[mwfdx]\b|"
    r"\(\s*(?:all genders?|alle geschlechter|gn\*?)\s*\)",
    re.IGNORECASE,
)
_NON_WORD = re.compile(r"[^\w+#]+")


def normalise_company(name: str) -> str:
    words = _NON_WORD.sub(" ", name.lower().replace("&", " ")).split()
    return " ".join(w for w in words if w not in _LEGAL_FORMS)


def normalise_title(title: str) -> str:
    return " ".join(_NON_WORD.sub(" ", _GENDER.sub(" ", title.lower())).split())


class DedupConfig(BaseModel):
    near_identical: float = Field(default=0.97, ge=0, le=1)
    same_role: float = Field(default=0.85, ge=0, le=1)


def is_duplicate(a: JobPosting, b: JobPosting, similarity: float, config: DedupConfig) -> bool:
    company = normalise_company(a.company)
    if company and company == normalise_company(b.company):
        return similarity >= config.same_role and normalise_title(a.title) == normalise_title(
            b.title
        )
    return similarity >= config.near_identical
