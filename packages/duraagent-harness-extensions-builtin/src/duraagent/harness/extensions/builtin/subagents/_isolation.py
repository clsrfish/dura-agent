"""Optional git worktree and tempdir workspace isolation for sub-agent Sessions."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from duraagent.harness.domain._validation import Json

logger = logging.getLogger(__name__)

IsolationMode = Literal["none", "worktree", "tempdir"]
VALID_ISOLATION_MODES = frozenset({"none", "worktree", "tempdir"})

_SAFE_SEGMENT = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_segment(value: str) -> str:
    cleaned = _SAFE_SEGMENT.sub("-", value.strip()).strip(".-")
    return cleaned or "subagent"


@dataclass(frozen=True, kw_only=True)
class WorkspaceIsolation:
    """Materialized workspace isolation metadata for a child sub-agent Session."""

    mode: IsolationMode
    path: str
    source_root: str | None = None
    git_root: str | None = None
    branch: str | None = None

    def to_json(self) -> dict[str, Json]:
        payload: dict[str, Json] = {
            "mode": self.mode,
            "path": self.path,
        }
        if self.source_root is not None:
            payload["source_root"] = self.source_root
        if self.git_root is not None:
            payload["git_root"] = self.git_root
        if self.branch is not None:
            payload["branch"] = self.branch
        return payload

    @classmethod
    def from_json(cls, data: object) -> WorkspaceIsolation | None:
        if not isinstance(data, dict):
            return None
        mode = data.get("mode")
        path = data.get("path")
        if mode not in VALID_ISOLATION_MODES or not isinstance(path, str) or not path.strip():
            return None
        source_root = data.get("source_root")
        git_root = data.get("git_root")
        branch = data.get("branch")
        return cls(
            mode=mode,  # type: ignore[arg-type]
            path=path,
            source_root=source_root if isinstance(source_root, str) else None,
            git_root=git_root if isinstance(git_root, str) else None,
            branch=branch if isinstance(branch, str) else None,
        )


async def _run_git(cwd: Path, *args: str) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_bytes, stderr_bytes = await proc.communicate()
    return (
        proc.returncode if proc.returncode is not None else 1,
        stdout_bytes.decode("utf-8", errors="replace").strip(),
        stderr_bytes.decode("utf-8", errors="replace").strip(),
    )


async def prepare_isolated_workspace(
    *,
    mode: IsolationMode,
    child_session_id: str,
    source_root: str | None,
    base_dir: str | None,
) -> WorkspaceIsolation | None:
    """Create (or idempotently reuse) an isolated workspace for a child sub-agent."""
    if mode == "none":
        return None

    slug = _sanitize_segment(child_session_id)

    if mode == "tempdir":
        if base_dir is not None:
            target = Path(base_dir).expanduser().resolve(strict=False) / slug
            target.mkdir(parents=True, exist_ok=True)
        else:
            target = Path(tempfile.mkdtemp(prefix=f"duraagent-subagent-{slug}-")).resolve()
        return WorkspaceIsolation(
            mode="tempdir",
            path=str(target),
            source_root=source_root,
        )

    # mode == "worktree"
    if not source_root:
        raise ValueError(
            "Worktree isolation requires a parent workspace root (configure [workspace] or "
            "extension_config['workspace']['root'])"
        )
    source_path = Path(source_root).expanduser().resolve(strict=False)
    if not source_path.is_dir():
        raise ValueError(f"Parent workspace root does not exist: {source_root!r}")

    rc, git_top, err = await _run_git(source_path, "rev-parse", "--show-toplevel")
    if rc != 0 or not git_top:
        detail = err or "not a git repo"
        raise ValueError(f"Worktree isolation requires a git repository at {source_path}: {detail}")
    git_root = Path(git_top).resolve()

    try:
        rel_offset = source_path.relative_to(git_root)
    except ValueError:
        rel_offset = Path(".")

    worktrees_parent = (
        Path(base_dir).expanduser().resolve(strict=False)
        if base_dir is not None
        else git_root / ".duraagent-worktrees"
    )
    worktrees_parent.mkdir(parents=True, exist_ok=True)
    worktree_dir = worktrees_parent / slug
    branch_name = f"duraagent/subagent/{slug}"

    if not worktree_dir.exists():
        # Reuse existing branch if it already exists from a prior crashed attempt
        branch_rc, _, _ = await _run_git(
            git_root, "show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"
        )
        if branch_rc == 0:
            add_rc, _, add_err = await _run_git(
                git_root, "worktree", "add", str(worktree_dir), branch_name
            )
        else:
            add_rc, _, add_err = await _run_git(
                git_root, "worktree", "add", "-b", branch_name, str(worktree_dir), "HEAD"
            )
        if add_rc != 0:
            raise RuntimeError(f"Failed to create git worktree at {worktree_dir}: {add_err}")

    effective_workspace = (worktree_dir / rel_offset).resolve()
    effective_workspace.mkdir(parents=True, exist_ok=True)

    return WorkspaceIsolation(
        mode="worktree",
        path=str(effective_workspace),
        source_root=str(source_path),
        git_root=str(git_root),
        branch=branch_name,
    )


async def cleanup_isolated_workspace(isolation: WorkspaceIsolation) -> bool:
    """Remove an isolated worktree or tempdir. Returns True if cleaned up."""
    if isolation.mode == "none":
        return False

    target = Path(isolation.path)

    if isolation.mode == "tempdir":
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            return True
        return False

    # mode == "worktree"
    git_root = Path(isolation.git_root) if isolation.git_root else None
    if git_root is None or not git_root.is_dir():
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            return True
        return False

    # Resolve the worktree root (target might be a subdirectory if source_root was nested)
    worktree_path = target
    if target.exists():
        rc, top, _ = await _run_git(target, "rev-parse", "--show-toplevel")
        if rc == 0 and top:
            worktree_path = Path(top).resolve()

    removed = False
    if worktree_path.exists() and worktree_path != git_root:
        rc, _, err = await _run_git(git_root, "worktree", "remove", "--force", str(worktree_path))
        if rc != 0:
            logger.warning("git worktree remove failed for %s: %s", worktree_path, err)
            shutil.rmtree(worktree_path, ignore_errors=True)
            await _run_git(git_root, "worktree", "prune")
        removed = True

    if isolation.branch:
        await _run_git(git_root, "branch", "-D", isolation.branch)

    return removed
