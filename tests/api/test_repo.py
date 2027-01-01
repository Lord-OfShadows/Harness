import stat
from pathlib import Path

import pytest

from harness.api.repo import CloneError, check_repo_url, clone, git_diff, remove_tree

HOSTS = ("github.com", "gitlab.com")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/owner/name", "https://github.com/owner/name"),
        ("https://GitHub.com/owner/name.git", "https://github.com/owner/name.git"),
        ("https://gitlab.com/a-b/c_d.e/", "https://gitlab.com/a-b/c_d.e"),
    ],
)
def test_check_repo_url_accepts_public_https_repos(url: str, expected: str) -> None:
    assert check_repo_url(url, HOSTS) == expected


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/owner/name",
        "git@github.com:owner/name.git",
        "file:///etc",
        "https://user:pw@github.com/owner/name",
        "https://github.com:8443/owner/name",
        "https://github.com/owner/name?x=1",
        "https://github.com/owner/name#frag",
        "https://example.com/owner/name",
        "https://github.com/owner",
        "https://github.com/owner/name/tree/main",
        "https://github.com/../name",
        "/local/path",
    ],
)
def test_check_repo_url_rejects_everything_else(url: str) -> None:
    with pytest.raises(ValueError):
        check_repo_url(url, HOSTS)


async def test_clone_makes_a_shallow_copy(origin: Path, tmp_path: Path) -> None:
    dest = tmp_path / "copy"
    await clone(str(origin), dest)
    assert (dest / "pkg" / "calc.py").read_text(encoding="utf-8").startswith("def add")


async def test_clone_of_a_missing_repo_raises_clone_error(tmp_path: Path) -> None:
    with pytest.raises(CloneError, match="git clone failed"):
        await clone(str(tmp_path / "nothing"), tmp_path / "copy")


async def test_git_diff_shows_changed_and_new_files(origin: Path, tmp_path: Path) -> None:
    dest = tmp_path / "copy"
    await clone(str(origin), dest)
    calc = dest / "pkg" / "calc.py"
    calc.write_text(calc.read_text(encoding="utf-8").replace("a - b", "a + b"), encoding="utf-8")
    (dest / "NEW.txt").write_text("hello\n", encoding="utf-8")
    diff = await git_diff(dest)
    assert "+    return a + b" in diff
    assert "-    return a - b" in diff
    assert "NEW.txt" in diff


async def test_git_diff_is_empty_without_changes(origin: Path, tmp_path: Path) -> None:
    await clone(str(origin), tmp_path / "copy")
    assert await git_diff(tmp_path / "copy") == ""


async def test_git_diff_outside_a_repository_is_empty(tmp_path: Path) -> None:
    assert await git_diff(tmp_path) == ""


def test_remove_tree_deletes_read_only_files(tmp_path: Path) -> None:
    folder = tmp_path / "scratch"
    folder.mkdir()
    locked = folder / "object"
    locked.write_text("x", encoding="utf-8")
    locked.chmod(stat.S_IREAD)
    remove_tree(folder)
    assert not folder.exists()
    remove_tree(folder)  # already gone: no error
