"""Split the experience bank into embeddable chunks with metadata.

One chunk per fact per language. Chunk ids are stable across runs (derived from the
item id, position and language), so re-ingesting only re-embeds what changed.
"""

from collections.abc import Iterator, Sequence

from jobcopilot.bank.schema import Bullet, ExperienceBank
from jobcopilot.models import Chunk, ChunkKind, Language, Track

ALL_TRACKS: list[Track] = list(Track)


def _tracks(*candidates: Sequence[Track] | None) -> list[Track]:
    """First non-empty track list wins; nothing set means every track."""
    for candidate in candidates:
        if candidate:
            return sorted(set(candidate), key=ALL_TRACKS.index)
    return list(ALL_TRACKS)


def _skills(*lists: Sequence[str]) -> list[str]:
    seen: dict[str, None] = {}
    for skills in lists:
        for skill in skills:
            seen.setdefault(skill.strip().lower(), None)
    return list(seen)


def _pick(text: dict[Language, str], language: Language) -> str:
    """Text in `language`, falling back to any available language."""
    return text.get(language) or next(iter(text.values()))


def _bullet_chunks(
    bullets: list[Bullet],
    *,
    id_prefix: str,
    kind: ChunkKind,
    context: dict[Language, str],
    parent_tracks: list[Track],
    parent_skills: Sequence[str] = (),
    **meta: str | None,
) -> Iterator[Chunk]:
    for index, bullet in enumerate(bullets):
        assert isinstance(bullet.text, dict)
        for language, text in bullet.text.items():
            yield Chunk(
                id=f"{id_prefix}:{index}:{language}",
                kind=kind,
                text=text.strip(),
                context=_pick(context, language),
                language=language,
                tracks=_tracks(bullet.tracks, parent_tracks),
                skills=_skills(parent_skills, bullet.skills),
                **meta,
            )


def chunk_bank(bank: ExperienceBank) -> list[Chunk]:
    chunks: list[Chunk] = []

    for role in bank.roles:
        assert isinstance(role.title, dict)
        context = {lang: f"{title} at {role.organisation}" for lang, title in role.title.items()}
        if Language.DE in role.title:
            context[Language.DE] = f"{role.title[Language.DE]} bei {role.organisation}"
        chunks += _bullet_chunks(
            role.bullets,
            id_prefix=f"role:{role.id}",
            kind=ChunkKind.ROLE_BULLET,
            context=context,
            parent_tracks=_tracks(role.tracks),
            role=_pick(role.title, Language.EN),
            organisation=role.organisation,
            start=role.start,
            end=role.end,
        )

    for project in bank.projects:
        tracks = _tracks(project.tracks)
        context = {Language.EN: f"Project {project.name}", Language.DE: f"Projekt {project.name}"}
        meta: dict[str, str | None] = {
            "project": project.name,
            "start": project.start,
            "end": project.end,
        }
        if project.summary:
            assert isinstance(project.summary, dict)
            for language, text in project.summary.items():
                chunks.append(
                    Chunk(
                        id=f"project:{project.id}:summary:{language}",
                        kind=ChunkKind.PROJECT_SUMMARY,
                        text=text.strip(),
                        context=context[language],
                        language=language,
                        tracks=tracks,
                        skills=_skills(project.skills),
                        **meta,
                    )
                )
        chunks += _bullet_chunks(
            project.bullets,
            id_prefix=f"project:{project.id}",
            kind=ChunkKind.PROJECT_BULLET,
            context=context,
            parent_tracks=tracks,
            parent_skills=project.skills,
            **meta,
        )

    for edu in bank.education:
        assert isinstance(edu.degree, dict)
        context = {lang: f"{degree}, {edu.institution}" for lang, degree in edu.degree.items()}
        tracks = _tracks(edu.tracks)
        for language, degree in edu.degree.items():
            chunks.append(
                Chunk(
                    id=f"education:{edu.id}:degree:{language}",
                    kind=ChunkKind.EDUCATION,
                    text=degree.strip(),
                    context=edu.institution,
                    language=language,
                    tracks=tracks,
                    organisation=edu.institution,
                    start=edu.start,
                    end=edu.end,
                )
            )
        chunks += _bullet_chunks(
            edu.details,
            id_prefix=f"education:{edu.id}",
            kind=ChunkKind.EDUCATION,
            context=context,
            parent_tracks=tracks,
            organisation=edu.institution,
            start=edu.start,
            end=edu.end,
        )

    for skill in bank.skills:
        slug = skill.name.strip().lower().replace(" ", "-")
        evidence = skill.evidence if isinstance(skill.evidence, dict) else {}
        languages = list(evidence) or [Language.EN]
        for language in languages:
            label = "Skill" if language == Language.EN else "Kenntnis"
            text = skill.name + (f" ({skill.level})" if skill.level else "")
            if language in evidence:
                text += f": {evidence[language].strip()}"
            chunks.append(
                Chunk(
                    id=f"skill:{slug}:{language}",
                    kind=ChunkKind.SKILL,
                    text=text,
                    context=label,
                    language=language,
                    tracks=_tracks(skill.tracks),
                    skills=_skills([skill.name]),
                )
            )

    return chunks
