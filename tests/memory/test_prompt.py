"""Tests for harness.memory.prompt."""

from __future__ import annotations

from pathlib import Path

from harness.memory.prompt import (
    MAX_INSTRUCTIONS_CHARS,
    build_system_prompt,
    read_instructions,
)
from harness.memory.skills import Skill


def skill(name: str) -> Skill:
    return Skill(name=name, description=f"{name} desc", body=f"{name} body", path=Path("x"))


def test_read_instructions_missing_or_cut(tmp_path: Path) -> None:
    assert read_instructions(tmp_path) == ""
    (tmp_path / "AGENTS.md").write_text("  use tabs  \n", encoding="utf-8")
    assert read_instructions(tmp_path) == "use tabs"
    (tmp_path / "AGENTS.md").write_text("x" * (MAX_INSTRUCTIONS_CHARS + 10), encoding="utf-8")
    text = read_instructions(tmp_path)
    assert text.endswith("[... AGENTS.md cut here]")
    assert len(text) < MAX_INSTRUCTIONS_CHARS + 40


def test_build_system_prompt_with_nothing_extra_is_the_base() -> None:
    assert build_system_prompt("BASE") == "BASE"


def test_build_system_prompt_orders_sections() -> None:
    prompt = build_system_prompt(
        "BASE",
        instructions="be brief",
        notes=["n1", "n2"],
        skills=[skill("a"), skill("b")],
        preloaded=[skill("b")],
    )
    order = [
        prompt.index(part)
        for part in (
            "BASE",
            "# Project instructions (AGENTS.md)\n\nbe brief",
            "- n1\n- n2",
            "- a: a desc\n- b: b desc",
            "# Skill: b\n\nb body",
        )
    ]
    assert order == sorted(order)
