"""Builds the system prompt from the base prompt plus what the harness knows about the
repository: its ``AGENTS.md``, saved notes, available skills and preloaded skills (D-64, D-65).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from harness.memory.skills import Skill

INSTRUCTIONS_FILE = "AGENTS.md"
MAX_INSTRUCTIONS_CHARS = 8_000


def read_instructions(repo: Path) -> str:
    """The repository's ``AGENTS.md``, cut to ``MAX_INSTRUCTIONS_CHARS``; ``""`` if none."""
    path = repo / INSTRUCTIONS_FILE
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""
    if len(text) > MAX_INSTRUCTIONS_CHARS:
        text = text[:MAX_INSTRUCTIONS_CHARS] + f"\n[... {INSTRUCTIONS_FILE} cut here]"
    return text


def build_system_prompt(
    base: str,
    *,
    instructions: str = "",
    notes: Sequence[str] = (),
    skills: Sequence[Skill] = (),
    preloaded: Sequence[Skill] = (),
) -> str:
    """``base`` followed by one section per non-empty part, in a fixed order."""
    parts = [base]
    if instructions:
        parts.append(f"# Project instructions ({INSTRUCTIONS_FILE})\n\n{instructions}")
    if notes:
        lines = "\n".join(f"- {note}" for note in notes)
        parts.append(f"# Your notes from earlier runs on this repository\n\n{lines}")
    if skills:
        lines = "\n".join(f"- {skill.name}: {skill.description}" for skill in skills)
        parts.append(
            "# Skills\n\nInstruction packs you can load with load_skill when the task "
            f"matches one:\n\n{lines}"
        )
    for skill in preloaded:
        parts.append(f"# Skill: {skill.name}\n\n{skill.body}")
    return "\n\n".join(parts)
