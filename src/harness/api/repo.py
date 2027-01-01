"""Checking a repository URL and making a shallow clone of it (D-82)."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import stat
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit

from harness.errors import HarnessError
from harness.process import kill_tree, new_group
from harness.safe_env import inherited_env

CLONE_TIMEOUT = 120.0
MAX_REPO_BYTES = 200_000_000
_PATH = re.compile(r"/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?(\.git)?/?")


class CloneError(HarnessError):
    """The repository couldn't be cloned; the message is safe to show the caller."""


def check_repo_url(url: str, hosts: Iterable[str]) -> str:
    """The URL if it is ``https://<allowed host>/<owner>/<name>``, else ``ValueError``.

    No credentials, ports, queries or fragments: only public repositories by their
    plain address.
    """
    parts = urlsplit(url.strip())
    if parts.scheme != "https":
        raise ValueError("the repository URL must start with https://")
    if parts.username or parts.password or parts.port:
        raise ValueError("the repository URL can't contain credentials or a port")
    if parts.query or parts.fragment:
        raise ValueError("the repository URL can't have a query or fragment")
    host = (parts.hostname or "").lower()
    allowed = [h.lower() for h in hosts]
    if host not in allowed:
        raise ValueError(f"repositories must be on {', '.join(allowed)}")
    if not _PATH.fullmatch(parts.path) or {".", ".."} & set(parts.path.split("/")):
        raise ValueError("the URL must point at a repository: https://host/owner/name")
    return f"https://{host}{parts.path.rstrip('/')}"


async def clone(url: str, dest: Path, *, timeout: float = CLONE_TIMEOUT) -> None:
    """``git clone --depth 1`` into ``dest`` (which must not exist).

    Git never prompts (a private repo fails instead of asking for a password), and the
    clone is refused past ``MAX_REPO_BYTES``.

    Raises:
        CloneError: git is missing, the clone failed or timed out, or it is too big.
    """
    git = shutil.which("git")
    if git is None:
        raise CloneError("git is not installed on the server")
    env = {**inherited_env(os.environ), "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    proc = await asyncio.create_subprocess_exec(
        git,
        "clone",
        "--depth",
        "1",
        "--single-branch",
        "--no-tags",
        "--quiet",
        url,
        str(dest),
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        **new_group(),
    )
    try:
        _, err = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        await kill_tree(proc)
        raise CloneError(f"cloning took longer than {timeout:g} seconds") from None
    except asyncio.CancelledError:
        await kill_tree(proc)
        raise
    if proc.returncode != 0:
        message = err.decode("utf-8", errors="replace").strip().splitlines()
        reason = message[-1] if message else f"exit code {proc.returncode}"
        raise CloneError(f"git clone failed: {reason[:300]}")
    size = sum(f.lstat().st_size for f in dest.rglob("*") if not f.is_symlink() and f.is_file())
    if size > MAX_REPO_BYTES:
        raise CloneError(f"the repository is over {MAX_REPO_BYTES // 1_000_000} MB")


MAX_DIFF_CHARS = 200_000


async def git_diff(root: Path, *, timeout: float = 30.0) -> str:
    """The agent's changes in ``root`` as a diff, new files included, cut at
    ``MAX_DIFF_CHARS``. Returns "" if git fails: the diff is a report, not the result."""
    git = shutil.which("git")
    if git is None:
        return ""
    env = {**inherited_env(os.environ), "GIT_TERMINAL_PROMPT": "0"}
    output = b""
    for args in (("add", "-A"), ("diff", "--cached", "--no-ext-diff", "--no-color")):
        proc = await asyncio.create_subprocess_exec(
            git,
            *args,
            cwd=root,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            **new_group(),
        )
        try:
            output, _ = await asyncio.wait_for(proc.communicate(), timeout)
        except TimeoutError:
            await kill_tree(proc)
            return ""
        except asyncio.CancelledError:
            await kill_tree(proc)
            raise
        if proc.returncode != 0:
            return ""
    text = output.decode("utf-8", errors="replace")
    if len(text) > MAX_DIFF_CHARS:
        text = text[:MAX_DIFF_CHARS] + f"\n[... diff cut at {MAX_DIFF_CHARS} characters ...]\n"
    return text


def remove_tree(path: Path) -> None:
    """Delete ``path``, including read-only files (git's objects on Windows)."""

    def make_writable(func: object, target: str, exc: BaseException) -> None:
        try:
            os.chmod(target, stat.S_IWRITE)
            os.remove(target)
        except OSError:
            pass  # best effort: a scratch folder left behind is not worth failing a run

    if path.exists():
        shutil.rmtree(path, onexc=make_writable)
