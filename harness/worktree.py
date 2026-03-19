from __future__ import annotations

import os
import shutil
from pathlib import Path

from .utils import ensure_dir, relative_to_repo, run_shell


def git(repo_root: Path, *args: str, cwd: Path | None = None) -> str:
    cmd = "git " + " ".join(args)
    completed = run_shell(cmd, cwd=cwd or repo_root)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip() or f"git command failed: {cmd}")
    return completed.stdout.strip()


def create_worktree(repo_root: Path, *, base_ref: str, worktree_root: Path, experiment_id: str, branch_prefix: str) -> tuple[Path, str]:
    ensure_dir(worktree_root)
    worktree_path = worktree_root / experiment_id
    branch = f"{branch_prefix}{experiment_id}"
    if worktree_path.exists():
        raise RuntimeError(f"Worktree path already exists: {worktree_path}")
    git(repo_root, "worktree", "add", "--detach", str(worktree_path), base_ref, cwd=repo_root)
    git(repo_root, "-C", str(worktree_path), "switch", "-c", branch, cwd=repo_root)
    return worktree_path, branch


def list_changed_files(worktree_path: Path, repo_root: Path) -> list[str]:
    diff = git(repo_root, "-C", str(worktree_path), "diff", "--name-only", "--relative", "HEAD", cwd=repo_root)
    untracked = git(repo_root, "-C", str(worktree_path), "ls-files", "--others", "--exclude-standard", cwd=repo_root)
    changed = {line.strip() for line in diff.splitlines() if line.strip()}
    changed.update(line.strip() for line in untracked.splitlines() if line.strip())
    return sorted(changed)


def capture_patch(worktree_path: Path, repo_root: Path) -> str:
    return git(repo_root, "-C", str(worktree_path), "diff", "--binary", "--relative", "HEAD", cwd=repo_root)


def commit_all(worktree_path: Path, repo_root: Path, *, message: str) -> None:
    env = os.environ.copy()
    env.setdefault("GIT_AUTHOR_NAME", "Codex Harness")
    env.setdefault("GIT_AUTHOR_EMAIL", "codex-harness@example.com")
    env.setdefault("GIT_COMMITTER_NAME", env["GIT_AUTHOR_NAME"])
    env.setdefault("GIT_COMMITTER_EMAIL", env["GIT_AUTHOR_EMAIL"])
    add_proc = run_shell("git add -A", cwd=worktree_path, env=env)
    if add_proc.returncode != 0:
        raise RuntimeError(add_proc.stderr.strip() or "git add failed")
    commit_proc = run_shell(f"git commit -m {message!r}", cwd=worktree_path, env=env)
    if commit_proc.returncode != 0:
        stderr = commit_proc.stderr.strip()
        stdout = commit_proc.stdout.strip()
        if "nothing to commit" in stderr or "nothing to commit" in stdout:
            return
        raise RuntimeError(stderr or stdout or "git commit failed")


def copy_into_worktree(source_dir: Path, worktree_path: Path, repo_root: Path) -> None:
    target_dir = worktree_path / relative_to_repo(source_dir, repo_root)
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.copytree(source_dir, target_dir)


def remove_worktree(repo_root: Path, *, worktree_path: Path, branch: str, keep_branch: bool = False) -> None:
    remove_proc = run_shell(f"git worktree remove --force {worktree_path}", cwd=repo_root)
    if remove_proc.returncode != 0:
        raise RuntimeError(remove_proc.stderr.strip() or remove_proc.stdout.strip() or f"Failed to remove worktree {worktree_path}")
    if not keep_branch:
        branch_proc = run_shell(f"git branch -D {branch}", cwd=repo_root)
        if branch_proc.returncode != 0:
            raise RuntimeError(branch_proc.stderr.strip() or branch_proc.stdout.strip() or f"Failed to delete branch {branch}")
