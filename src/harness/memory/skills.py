"""Skills: instruction packs the agent loads when a task needs them (D-65).

A skill is a folder holding ``SKILL.md``: a front matter block with ``name`` and
``description``, then the instructions::

    ---
    name: go-tests
    description: How to run and read Go tests in this repo.
    ---
    Run `go test ./...` ...

Only names and descriptions go in the system prompt; ``load_skill`` returns the body when
the model asks for it, so unused skills cost a line each.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.errors import ToolError
from harness.tools.registry import Tool

log = logging.getLogger(__name__)

SKILL_FILE = "SKILL.md"
USER_SKILLS_DIR = Path.home() / ".harness" / "skills"
REPO_SKILLS_DIR = Path(".harness") / "skills"
SKILL_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
MAX_DESCRIPTION_CHARS = 300
MAX_SKILL_BYTES = 50_000


class Skill(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    body: str
    path: Path


class SkillError(ValueError):
    """A ``SKILL.md`` that can't be used; the message says why."""


def parse_skill(path: Path) -> Skill:
    """Read one ``SKILL.md``.

    Raises:
        SkillError: no front matter, a missing or invalid ``name`` / ``description``, a
            name that differs from the folder's, or a file over ``MAX_SKILL_BYTES``.
    """
    if path.stat().st_size > MAX_SKILL_BYTES:
        raise SkillError(f"over {MAX_SKILL_BYTES:,} bytes")
    try:
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError:
        raise SkillError("not UTF-8 text") from None
    match = re.match(r"---\n(.*?)\n---\n?(.*)", text, re.DOTALL)
    if match is None:
        raise SkillError("missing the --- front matter block")
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip().strip("\"'")
    name = fields.get("name", "")
    description = fields.get("description", "")
    if not SKILL_NAME.fullmatch(name):
        raise SkillError(f"name {name!r} must be lowercase letters, digits and hyphens")
    if name != path.parent.name:
        raise SkillError(f"name {name!r} differs from its folder {path.parent.name!r}")
    if not description:
        raise SkillError("description is missing")
    if len(description) > MAX_DESCRIPTION_CHARS:
        raise SkillError(f"description is over {MAX_DESCRIPTION_CHARS} characters")
    body = match.group(2).strip()
    if not body:
        raise SkillError("the instructions after the front matter are empty")
    return Skill(name=name, description=description, body=body, path=path)


def skill_dirs(repo: Path, user_dir: Path = USER_SKILLS_DIR) -> list[Path]:
    """Where skills are looked for, first wins: the repo's ``.harness/skills``, then the user's."""
    return [repo / REPO_SKILLS_DIR, user_dir]


def load_skills(dirs: Iterable[Path]) -> tuple[list[Skill], list[str]]:
    """Every valid skill under ``dirs`` (sorted by name) and a warning per skipped one.

    A name found in an earlier directory hides the same name in later ones.
    """
    found: dict[str, Skill] = {}
    warnings: list[str] = []
    for directory in dirs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob(f"*/{SKILL_FILE}")):
            try:
                skill = parse_skill(path)
            except (SkillError, OSError) as exc:
                warnings.append(f"skipped skill {path}: {exc}")
                continue
            found.setdefault(skill.name, skill)
    return sorted(found.values(), key=lambda s: s.name), warnings


def pick_skills(skills: Sequence[Skill], names: Iterable[str]) -> list[Skill]:
    """The skills called ``names``, in that order.

    Raises:
        SkillError: for a name no skill has (the message lists the available ones).
    """
    by_name = {skill.name: skill for skill in skills}
    picked = []
    for name in names:
        if name not in by_name:
            available = ", ".join(by_name) or "none"
            raise SkillError(f"no skill named {name!r}; available: {available}")
        picked.append(by_name[name])
    return picked


class LoadSkillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The skill's name, as listed under Skills.")


class LoadSkillTool(Tool[LoadSkillArgs]):
    """Returns a skill's instructions."""

    name = "load_skill"
    description = (
        "Load the full instructions of a skill listed in the system prompt. Load one when "
        "the task matches its description, then follow it."
    )
    args_model = LoadSkillArgs

    def __init__(self, skills: Sequence[Skill]) -> None:
        self.skills = list(skills)

    async def run(self, args: LoadSkillArgs) -> str:
        try:
            (skill,) = pick_skills(self.skills, [args.name])
        except SkillError as exc:
            raise ToolError(str(exc)) from None
        return skill.body
