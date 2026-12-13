"""Unit tests for sub-agent git worktree and tempdir workspace isolation."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from duraagent.harness.extensions.builtin.subagents import (
    cleanup_isolated_workspace,
    prepare_isolated_workspace,
)
from tests._support.spec import spec


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    (repo_dir / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )


@spec(
    given="a git repo",
    when="preparing and cleaning a worktree",
    then="isolate and remove branch",
)
async def test_worktree_isolation_creates_isolated_branch_and_cleans_up(tmp_path: Path):
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    base_dir = tmp_path / "worktrees"

    isolation = await prepare_isolated_workspace(
        mode="worktree",
        child_session_id="subagent-abc123",
        source_root=str(repo),
        base_dir=str(base_dir),
    )
    assert isolation is not None
    assert isolation.mode == "worktree"
    assert isolation.branch == "duraagent/subagent/subagent-abc123"
    wt_path = Path(isolation.path)
    assert wt_path.is_dir()
    assert (wt_path / "README.md").read_text(encoding="utf-8") == "hello\n"

    # Writing in the isolated worktree does not affect the main checkout
    (wt_path / "child-only.txt").write_text("isolated", encoding="utf-8")
    assert not (repo / "child-only.txt").exists()

    # Repeated preparation for the same child_session_id is idempotent
    reused = await prepare_isolated_workspace(
        mode="worktree",
        child_session_id="subagent-abc123",
        source_root=str(repo),
        base_dir=str(base_dir),
    )
    assert reused == isolation

    # Cleanup removes both the worktree directory and its branch
    cleaned = await cleanup_isolated_workspace(isolation)
    assert cleaned is True
    assert not wt_path.exists()
    branches = subprocess.run(
        ["git", "branch", "--list", isolation.branch],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert branches == ""


@spec(
    given="a scratch dir",
    when="preparing and cleaning a tempdir",
    then="create and remove it",
)
async def test_tempdir_isolation_creates_and_cleans_up_directory(tmp_path: Path):
    base_dir = tmp_path / "scratch"
    isolation = await prepare_isolated_workspace(
        mode="tempdir",
        child_session_id="subagent-tmp1",
        source_root=None,
        base_dir=str(base_dir),
    )
    assert isolation is not None
    assert isolation.mode == "tempdir"
    target = Path(isolation.path)
    assert target.is_dir()
    (target / "note.txt").write_text("ok", encoding="utf-8")

    assert await cleanup_isolated_workspace(isolation) is True
    assert not target.exists()


@spec(
    given="a non-git directory",
    when="preparing a worktree workspace",
    then="ValueError is raised",
)
async def test_worktree_isolation_rejects_non_git_directory(tmp_path: Path):
    plain_dir = tmp_path / "not-a-repo"
    plain_dir.mkdir()
    with pytest.raises(ValueError, match="git repository"):
        await prepare_isolated_workspace(
            mode="worktree",
            child_session_id="subagent-fail",
            source_root=str(plain_dir),
            base_dir=None,
        )
