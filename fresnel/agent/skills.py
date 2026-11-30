"""Skills: markdown playbooks the agent loads on demand.

A skill is a `.md` file with a small frontmatter block:

    ---
    name: train-and-evaluate
    description: One line saying when to use it.
    ---
    Steps, tool names, pitfalls...

Built-ins ship in `fresnel/agent/skills/`; yours go in `<FRESNEL_HOME>/skills/`
and win on a name clash. The system prompt lists only names + descriptions; the
agent calls `load_skill(name)` to read the body when it needs it, so a long
playbook costs nothing until it is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fresnel.runtime.control import home_dir

BUILTIN = Path(__file__).parent / "skills"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    source: str  # "builtin" | "user"


def parse(text: str, fallback_name: str, source: str) -> Skill:
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        head, sep, rest = text[3:].partition("\n---")
        if sep:
            for line in head.strip().splitlines():
                key, _, value = line.partition(":")
                meta[key.strip()] = value.strip()
            body = rest.lstrip("\n")
    return Skill(
        name=meta.get("name", fallback_name),
        description=meta.get("description", ""),
        body=body.strip(),
        source=source,
    )


def all_skills(home: Path | str | None = None) -> dict[str, Skill]:
    found: dict[str, Skill] = {}
    for directory, source in (
        (BUILTIN, "builtin"),
        (home_dir(home) / "skills", "user"),
    ):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.md")):
            skill = parse(path.read_text(encoding="utf-8"), path.stem, source)
            found[skill.name] = skill
    return found


def catalog(names: list[str] | None, home: Path | str | None = None) -> str:
    """The `- name: description` list for a system prompt."""
    skills = all_skills(home)
    keep = [s for s in skills.values() if names is None or s.name in names]
    return "\n".join(f"- {s.name}: {s.description}" for s in keep) or "(none)"
