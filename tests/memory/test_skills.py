"""Tests for harness.memory.skills."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.memory.skills import (
    LoadSkillTool,
    SkillError,
    load_skills,
    parse_skill,
    pick_skills,
    skill_dirs,
)
from harness.tools.registry import ToolRegistry
from harness.types import ToolCall


def write_skill(base: Path, folder: str, text: str) -> Path:
    path = base / folder / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


GOOD = '---\nname: go-tests\ndescription: "Run Go tests."\n---\nUse `go test ./...`.\n'


def test_parse_skill_reads_front_matter_and_body(tmp_path: Path) -> None:
    skill = parse_skill(write_skill(tmp_path, "go-tests", GOOD))
    assert (skill.name, skill.description, skill.body) == (
        "go-tests",
        "Run Go tests.",
        "Use `go test ./...`.",
    )


def test_parse_skill_accepts_crlf(tmp_path: Path) -> None:
    skill = parse_skill(write_skill(tmp_path, "go-tests", GOOD.replace("\n", "\r\n")))
    assert skill.body == "Use `go test ./...`."


@pytest.mark.parametrize(
    ("folder", "text", "message"),
    [
        ("a", "no front matter", "front matter"),
        ("Bad", "---\nname: Bad\ndescription: d\n---\nbody", "lowercase"),
        ("a", "---\nname: b\ndescription: d\n---\nbody", "differs from its folder"),
        ("a", "---\nname: a\n---\nbody", "description is missing"),
        ("a", "---\nname: a\ndescription: " + "d" * 301 + "\n---\nbody", "over 300"),
        ("a", "---\nname: a\ndescription: d\n---\n  \n", "empty"),
    ],
)
def test_parse_skill_rejects_bad_files(
    tmp_path: Path, folder: str, text: str, message: str
) -> None:
    with pytest.raises(SkillError, match=message):
        parse_skill(write_skill(tmp_path, folder, text))


def test_load_skills_sorts_hides_duplicates_and_warns(tmp_path: Path) -> None:
    repo_dir, user_dir = tmp_path / "repo", tmp_path / "user"
    write_skill(repo_dir, "go-tests", GOOD)
    write_skill(user_dir, "go-tests", GOOD.replace("Run Go tests.", "user version"))
    write_skill(user_dir, "alpha", "---\nname: alpha\ndescription: first\n---\nA")
    write_skill(user_dir, "broken", "nope")
    skills, warnings = load_skills([repo_dir, user_dir, tmp_path / "missing"])
    assert [s.name for s in skills] == ["alpha", "go-tests"]
    assert skills[1].description == "Run Go tests."
    assert len(warnings) == 1 and "broken" in warnings[0]


def test_skill_dirs_puts_the_repo_first(tmp_path: Path) -> None:
    dirs = skill_dirs(tmp_path, tmp_path / "user")
    assert dirs == [tmp_path / ".harness" / "skills", tmp_path / "user"]


def test_pick_skills_names_the_missing_one(tmp_path: Path) -> None:
    skills, _ = load_skills([tmp_path])
    write_skill(tmp_path, "go-tests", GOOD)
    skills, _ = load_skills([tmp_path])
    assert pick_skills(skills, ["go-tests"]) == skills
    with pytest.raises(SkillError, match="available: go-tests"):
        pick_skills(skills, ["nope"])


async def test_load_skill_tool_returns_the_body(tmp_path: Path) -> None:
    write_skill(tmp_path, "go-tests", GOOD)
    skills, _ = load_skills([tmp_path])
    registry = ToolRegistry()
    registry.register(LoadSkillTool(skills))
    ok = await registry.execute(ToolCall(id="1", name="load_skill", arguments={"name": "go-tests"}))
    assert ok.output == "Use `go test ./...`." and not ok.is_error
    bad = await registry.execute(ToolCall(id="2", name="load_skill", arguments={"name": "x"}))
    assert bad.is_error and "no skill named 'x'" in bad.output


def test_the_example_skill_is_valid() -> None:
    example = Path(__file__).parents[2] / "examples" / "skills" / "go-tests" / "SKILL.md"
    assert parse_skill(example).name == "go-tests"
