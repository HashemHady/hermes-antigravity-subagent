"""Git worktree isolation and post-run change inspection for agy subagent tasks."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path


_HASH_LIMIT_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class GitSnapshot:
    is_git_repo: bool
    repo_root: str
    head_sha: str
    dirty: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Uncommitted path -> (git status code, content fingerprint)."""


@dataclass(frozen=True, slots=True)
class DiffSummary:
    files_changed: list[str]
    diff_stat: str
    mutated: bool


def _run_git(cwd: str, args: list[str], timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    cmd = ["git", *args]
    try:
        return subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="surrogateescape",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(cmd, 124, "", str(exc))


def _fingerprint(path: Path) -> str:
    try:
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            return f"link:{os.readlink(path)}"
        if not stat.S_ISREG(info.st_mode):
            return "other"
        if info.st_size > _HASH_LIMIT_BYTES:
            return f"stat:{info.st_size}:{info.st_mtime_ns}"
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return "absent"
    except OSError as exc:
        return f"unreadable:{exc.errno}"


def snapshot_git(workdir: str) -> GitSnapshot:
    """Capture HEAD plus every uncommitted path and its content.

    Content matters: editing a file that was already modified leaves `git status` output identical.
    """
    root_res = _run_git(workdir, ["rev-parse", "--show-toplevel"])
    if root_res.returncode != 0:
        return GitSnapshot(is_git_repo=False, repo_root="", head_sha="")

    repo_root = root_res.stdout.strip()
    head_res = _run_git(repo_root, ["rev-parse", "--verify", "HEAD"])
    status_res = _run_git(repo_root, ["status", "--porcelain=v1", "-z", "--untracked-files=all"], timeout=60.0)
    if status_res.returncode != 0:
        return GitSnapshot(is_git_repo=False, repo_root="", head_sha="")

    dirty: dict[str, tuple[str, str]] = {}
    entries = iter(status_res.stdout.split("\0"))
    for entry in entries:
        if len(entry) < 4:
            continue
        code, path = entry[:2], entry[3:]
        dirty[path] = (code, _fingerprint(Path(repo_root) / path))
        if "R" in code or "C" in code:
            next(entries, None)  # -z puts the original path in its own field
    return GitSnapshot(
        is_git_repo=True,
        repo_root=repo_root,
        head_sha=head_res.stdout.strip() if head_res.returncode == 0 else "",
        dirty=dirty,
    )


def diff_since_snapshot(workdir: str, before: GitSnapshot) -> DiffSummary:
    """Report only what changed since `before`, including edits to already-dirty files and new commits."""
    if not before.is_git_repo:
        return DiffSummary(files_changed=[], diff_stat="", mutated=False)

    after = snapshot_git(workdir)
    if not after.is_git_repo:
        return DiffSummary(files_changed=[], diff_stat="", mutated=True)

    changed = {p for p in before.dirty.keys() | after.dirty.keys() if before.dirty.get(p) != after.dirty.get(p)}
    head_moved = after.head_sha != before.head_sha
    if head_moved and before.head_sha and after.head_sha:
        names = _run_git(after.repo_root, ["diff", "--name-only", "-z", before.head_sha, after.head_sha])
        changed.update(n for n in names.stdout.split("\0") if n)

    files = sorted(changed)
    diff_stat = ""
    if files:
        base = [before.head_sha] if before.head_sha else []
        res = _run_git(after.repo_root, ["--literal-pathspecs", "diff", "--stat", *base, "--", *files[:200]])
        diff_stat = res.stdout.strip()
    printable = [f.encode("utf-8", "surrogateescape").decode("utf-8", "replace") for f in files]
    return DiffSummary(files_changed=printable, diff_stat=diff_stat, mutated=bool(files) or head_moved)


def create_isolated_worktree(workdir: str, data_dir: Path, label: str = "task") -> tuple[str, str]:
    """Create a detached git worktree under `data_dir/worktrees/` for safe isolated edits.

    Returns `(worktree_path, repo_root)`. Raises ValueError if `workdir` is not a git repo.
    """
    snap = snapshot_git(workdir)
    if not snap.is_git_repo or not snap.repo_root:
        raise ValueError(f"Cannot create isolated git worktree: '{workdir}' is not inside a git repository.")

    slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in label.lower())[:24].strip("-") or "task"
    digest = hashlib.sha256(f"{snap.repo_root}:{time.time_ns()}:{label}".encode()).hexdigest()[:8]
    worktrees_dir = Path(data_dir) / "worktrees"
    worktrees_dir.mkdir(parents=True, exist_ok=True)
    wt_path = worktrees_dir / f"agy-{slug}-{digest}"

    ref = snap.head_sha or "HEAD"
    res = _run_git(snap.repo_root, ["worktree", "add", "--detach", str(wt_path), ref], timeout=30.0)
    if res.returncode != 0:
        raise RuntimeError(f"git worktree add failed: {res.stderr.strip() or res.stdout.strip()}")

    # Preserve relative subdirectory inside the repo if the caller pointed at a subdir.
    try:
        rel = Path(workdir).resolve().relative_to(Path(snap.repo_root).resolve())
    except ValueError:
        rel = Path(".")
    effective_dir = (wt_path / rel).resolve()
    return str(effective_dir), str(wt_path)


def remove_worktree(worktree_path: str, *, force: bool = False) -> tuple[bool, str]:
    """Remove a previously created git worktree cleanly."""
    wt = Path(worktree_path).expanduser().resolve()
    if not wt.exists():
        return True, f"Worktree already removed: {wt}"

    args = ["worktree", "remove"]
    if force:
        args.append("--force")
    args.append(str(wt))
    res = _run_git(str(wt), args, timeout=30.0)
    if res.returncode == 0:
        return True, f"Removed worktree: {wt}"
    return False, res.stderr.strip() or res.stdout.strip() or "git worktree remove failed"
