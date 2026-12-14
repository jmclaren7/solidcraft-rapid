#!/usr/bin/env python3
"""Enforce a hard disk usage ceiling on self-hosted SolidCraft CI runners.

Keeps total filesystem usage on self-hosted runners under a configurable cap
(default: 200 GB = 200_000_000_000 bytes, ~186.3 GiB) while preserving as much
warm build cache as possible.

Usage:
    python3 -I .github/scripts/fork_runner_disk.py --phase pre --job-kind check
    python3 -I .github/scripts/fork_runner_disk.py --phase post --job-kind release
    python3 -I .github/scripts/fork_runner_disk.py --phase report

Phases:
  pre     Before a build: cleans dead/ephemeral data, then trims caches down to
          the pre-build target (default 135 GB) so the upcoming build stays
          below the 200 GB ceiling at peak.
  post    After a build (`if: always()`): cleans ephemeral workspace/temp files,
          then trims caches down to the post-build target (default 175 GB) so
          the runner stays well below 200 GB at rest.
  report  Prints current filesystem usage and cache breakdown without deleting.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

GB = 1_000_000_000
GIB = 1024 ** 3

DEFAULT_MAX_USED_GB = 200.0
DEFAULT_PRE_TARGET_GB = 135.0
DEFAULT_POST_TARGET_GB = 175.0
DEFAULT_TARGET_DIR_PRE_MAX_GB = 90.0
DEFAULT_TARGET_DIR_POST_MAX_GB = 115.0
DEFAULT_MIN_FREE_GB = 30.0
DEFAULT_CRITICAL_FREE_GB = 10.0

DIAG_MAX_AGE_SECS = 3 * 24 * 3600
DIAG_ACTIVE_GRACE_SECS = 3600
TMP_MAX_AGE_SECS = 24 * 3600
ORPHAN_TEST_BIN_MIN_AGE_SECS = 6 * 3600
ORPHAN_TEST_BIN_KEEP = 2

# Matches Cargo's hashed artifact names inside deps/, e.g. `solidcraft_engine-a1b2c3d4e5f60718`.
HASHED_BIN_RE = re.compile(r"^(.+)-([0-9a-f]{16})$")
TOOLCHAIN_CHANNEL_RE = re.compile(r'^\s*channel\s*=\s*"([^"]+)"', re.MULTILINE)

PROTECTED_TMP_PREFIXES = (
    ".",
    "ssh-",
    "systemd-",
    "tmux-",
    "dbus-",
    "pulse-",
    "snap",
    "wsl",
    "orbit-",
    "keyring-",
)

CHECK_INACTIVE_PROFILES = (
    "x86_64-pc-windows-msvc",
    "release",
    "profiling",
    "wasm32-unknown-unknown",
    "goldens",
    "clippy",
    "debug",
)

RELEASE_INACTIVE_PROFILES = (
    "ci",
    "clippy",
    "goldens",
    "debug",
    "wasm32-unknown-unknown",
    "profiling",
)


@dataclass(frozen=True)
class DiskUsage:
    total: int
    used: int
    free: int


@dataclass(frozen=True)
class RunnerPaths:
    target_dir: Path
    sccache_dir: Path
    legacy_sccache_dir: Path | None
    xwin_cache_dir: Path
    usd_brep_cache: Path
    workspace_dir: Path | None
    runner_temp: Path | None
    runner_diag_dir: Path | None
    cargo_home: Path
    rustup_home: Path
    tmp_dir: Path | None
    home_dir: Path


@dataclass(frozen=True)
class BudgetConfig:
    phase: str
    job_kind: str
    max_used_bytes: int
    phase_target_bytes: int
    target_dir_max_bytes: int
    min_free_bytes: int
    critical_free_bytes: int


def fmt_bytes(n: int) -> str:
    return f"{n / GB:.1f} GB ({n / GIB:.1f} GiB)"


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val >= 0 else default
    except ValueError:
        return default


def resolve_path(raw: str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(raw)))


def is_safe_to_delete(path: Path, home_dir: Path) -> bool:
    """Refuse to delete filesystem roots, $HOME itself, or very shallow system paths."""
    try:
        resolved = Path(os.path.abspath(str(path)))
        home_abs = Path(os.path.abspath(str(home_dir)))
    except OSError:
        return False
    if resolved == Path("/") or resolved == home_abs:
        return False
    # Never delete top-level system dirs like /home, /usr, /var, /tmp, /etc.
    if len(resolved.parts) <= 2:
        return False
    return True


def dir_size(path: Path) -> int:
    """Compute recursive disk usage (bytes) without following symlinks."""
    if not path.exists() and not path.is_symlink():
        return 0
    try:
        st = path.lstat()
    except OSError:
        return 0
    if stat.S_ISLNK(st.st_mode):
        return 0
    if stat.S_ISREG(st.st_mode):
        return st.st_blocks * 512 if hasattr(st, "st_blocks") and st.st_blocks > 0 else st.st_size
    if not stat.S_ISDIR(st.st_mode):
        return 0

    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        est = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISLNK(est.st_mode):
                        continue
                    if stat.S_ISDIR(est.st_mode):
                        stack.append(Path(entry.path))
                    elif stat.S_ISREG(est.st_mode):
                        total += est.st_blocks * 512 if hasattr(est, "st_blocks") and est.st_blocks > 0 else est.st_size
        except OSError:
            continue
    return total


def remove_path(path: Path, home_dir: Path) -> bool:
    """Safely remove a file, symlink, or directory tree. Returns True if anything existed."""
    if not is_safe_to_delete(path, home_dir):
        print(f"disk-guard: refusing to delete unsafe path {path}", file=sys.stderr)
        return False
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return False

    try:
        if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
        return True
    except OSError as exc:
        print(f"disk-guard: warning: failed to remove {path}: {exc}", file=sys.stderr)
        return False


def clear_dir_contents(path: Path, home_dir: Path) -> bool:
    """Delete all children inside `path` while keeping `path` itself."""
    if not is_safe_to_delete(path, home_dir):
        print(f"disk-guard: refusing to clear unsafe dir {path}", file=sys.stderr)
        return False
    if not path.is_dir() or path.is_symlink():
        return False
    removed_any = False
    try:
        entries = list(path.iterdir())
    except OSError:
        return False
    for child in entries:
        if child.name == "lost+found":
            continue
        if remove_path(child, home_dir):
            removed_any = True
    return removed_any


def stop_sccache() -> None:
    if shutil.which("sccache"):
        try:
            subprocess.run(
                ["sccache", "--stop-server"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass


def read_fs_usage(path: Path) -> DiskUsage:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return DiskUsage(total=usage.total, used=usage.used, free=usage.free)


def find_incremental_dirs(target_dir: Path) -> list[Path]:
    """Find Cargo `incremental/` directories up to depth 3 inside `target_dir`."""
    found: list[Path] = []
    if not target_dir.is_dir():
        return found

    def walk(cur: Path, depth: int) -> None:
        if depth > 3:
            return
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if not entry.is_dir(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    p = Path(entry.path)
                    if entry.name == "incremental":
                        found.append(p)
                    elif entry.name not in ("deps", "build", ".fingerprint", "examples", "tmp"):
                        walk(p, depth + 1)
        except OSError:
            pass

    walk(target_dir, 1)
    return sorted(found)


def find_deps_dirs(target_dir: Path) -> list[Path]:
    """Find Cargo `deps/` directories up to depth 3 inside `target_dir`."""
    found: list[Path] = []
    if not target_dir.is_dir():
        return found

    def walk(cur: Path, depth: int) -> None:
        if depth > 3:
            return
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if not entry.is_dir(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    p = Path(entry.path)
                    if entry.name == "deps":
                        found.append(p)
                    elif entry.name not in ("build", ".fingerprint", "incremental", "examples", "tmp"):
                        walk(p, depth + 1)
        except OSError:
            pass

    walk(target_dir, 1)
    return sorted(found)


def prune_duplicate_test_binaries(
    target_dir: Path,
    home_dir: Path,
    now: float,
    keep_per_stem: int = ORPHAN_TEST_BIN_KEEP,
    min_age_secs: float = ORPHAN_TEST_BIN_MIN_AGE_SECS,
) -> int:
    """Prune stale duplicate executable test binaries in Cargo `deps/` directories.

    Cargo accumulates old `<crate_or_test>-<16hex>` executables in `deps/` across
    branch switches and upstream syncs. Keeping the newest `keep_per_stem` hashes
    per stem preserves the active build while reclaiming gigabytes of old test
    binaries without touching `.rlib`/`.rmeta` dependency artifacts.
    """
    removed_files = 0
    for deps_dir in find_deps_dirs(target_dir):
        by_stem: dict[str, list[tuple[float, Path, str]]] = {}
        try:
            with os.scandir(deps_dir) as it:
                for entry in it:
                    name = entry.name
                    if "." in name:
                        continue
                    m = HASHED_BIN_RE.match(name)
                    if not m:
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    if (st.st_mode & 0o111) == 0:
                        continue
                    stem = m.group(1)
                    by_stem.setdefault(stem, []).append((st.st_mtime, Path(entry.path), name))
        except OSError:
            continue

        for entries in by_stem.values():
            if len(entries) <= keep_per_stem:
                continue
            entries.sort(key=lambda item: item[0], reverse=True)
            for mtime, bin_path, name in entries[keep_per_stem:]:
                if (now - mtime) < min_age_secs:
                    continue
                if remove_path(bin_path, home_dir):
                    removed_files += 1
                for ext in (".d", ".dwp", ".pdb"):
                    companion = deps_dir / f"{name}{ext}"
                    if companion.exists() and remove_path(companion, home_dir):
                        removed_files += 1
    return removed_files


def prune_files_older_than(root: Path, home_dir: Path, max_age_secs: float, now: float) -> int:
    """Delete files under `root` older than `max_age_secs`, then prune empty dirs."""
    if not root.is_dir() or not is_safe_to_delete(root, home_dir):
        return 0
    cutoff = now - max_age_secs
    removed = 0
    for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
        cur = Path(dirpath)
        for fname in filenames:
            fpath = cur / fname
            try:
                st = fpath.lstat()
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode):
                continue
            if st.st_mtime < cutoff:
                try:
                    fpath.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        if cur != root:
            try:
                if not any(cur.iterdir()):
                    cur.rmdir()
            except OSError:
                pass
    return removed


def prune_diag_logs(diag_dir: Path | None, home_dir: Path, now: float) -> int:
    """Remove old GitHub Actions runner `_diag` logs while preserving recent/active ones."""
    if diag_dir is None or not diag_dir.is_dir() or not is_safe_to_delete(diag_dir, home_dir):
        return 0
    removed = 0
    for dirpath, _, filenames in os.walk(diag_dir, followlinks=False):
        cur = Path(dirpath)
        for fname in filenames:
            fpath = cur / fname
            try:
                st = fpath.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            age = now - st.st_mtime
            if age < DIAG_ACTIVE_GRACE_SECS or age < DIAG_MAX_AGE_SECS:
                continue
            try:
                fpath.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


def prune_user_tmp(tmp_dir: Path | None, home_dir: Path, now: float, uid: int | None = None) -> int:
    """Remove stale top-level `/tmp` entries owned by the runner user."""
    if tmp_dir is None or not tmp_dir.is_dir():
        return 0
    owner_uid = os.getuid() if uid is None else uid
    removed = 0
    try:
        with os.scandir(tmp_dir) as it:
            for entry in it:
                name = entry.name
                if any(name.startswith(prefix) for prefix in PROTECTED_TMP_PREFIXES):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if st.st_uid != owner_uid:
                    continue
                if (now - st.st_mtime) < TMP_MAX_AGE_SECS:
                    continue
                if stat.S_ISSOCK(st.st_mode) or stat.S_ISFIFO(st.st_mode):
                    continue
                if remove_path(Path(entry.path), home_dir):
                    removed += 1
    except OSError:
        pass
    return removed


def pinned_rustup_channels(workspace_dir: Path | None) -> set[str]:
    """Read Rust toolchain channels pinned in `rust-toolchain.toml` files."""
    channels: set[str] = set()
    if workspace_dir is None:
        return channels
    for rel in ("rust-toolchain.toml", "solidcore/rust-toolchain.toml"):
        p = workspace_dir / rel
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            continue
        m = TOOLCHAIN_CHANNEL_RE.search(text)
        if m:
            channels.add(m.group(1).strip())
    return channels


def prune_unused_rustup_toolchains(
    workspace_dir: Path | None,
    run_cmd: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
) -> list[str]:
    """Uninstall rustup toolchains that are neither default/active nor pinned in the repo."""
    if run_cmd is None:
        if not shutil.which("rustup"):
            return []

        def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)

    res = run_cmd(["rustup", "toolchain", "list"])
    if res.returncode != 0:
        return []
    pinned = pinned_rustup_channels(workspace_dir)
    if not pinned:
        # Never prune toolchains if we couldn't read the repo's pinned channels.
        return []

    uninstalled: list[str] = []
    for raw_line in res.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Keep default or currently active toolchains unconditionally.
        if "(default)" in line or "(active" in line or "(override)" in line:
            continue
        name = line.split()[0]
        if any(name == ch or name.startswith(f"{ch}-") for ch in pinned):
            continue
        rm_res = run_cmd(["rustup", "toolchain", "uninstall", name])
        if rm_res.returncode == 0:
            uninstalled.append(name)
    return uninstalled


def detect_paths(args: argparse.Namespace) -> RunnerPaths:
    home_dir = resolve_path(args.home_dir or os.environ.get("HOME", "/tmp"))
    runner_ws_raw = args.runner_workspace or os.environ.get("RUNNER_WORKSPACE", "")
    gh_ws_raw = args.workspace_dir or os.environ.get("GITHUB_WORKSPACE", "")
    runner_temp_raw = args.runner_temp or os.environ.get("RUNNER_TEMP", "")

    if runner_ws_raw:
        runner_work_root = resolve_path(runner_ws_raw).parent
    elif gh_ws_raw:
        runner_work_root = resolve_path(gh_ws_raw).parent
    else:
        runner_work_root = home_dir

    target_dir = resolve_path(
        args.target_dir
        or os.environ.get("CARGO_TARGET_DIR")
        or str(runner_work_root / "solidcraft-x2w-target")
    )
    sccache_dir = resolve_path(
        args.sccache_dir
        or os.environ.get("SCCACHE_DIR")
        or str(runner_work_root / "solidcraft-x2w-sccache")
    )
    default_legacy_sccache = resolve_path(str(home_dir / ".cache" / "sccache"))
    legacy_sccache = None if default_legacy_sccache == sccache_dir else default_legacy_sccache

    xwin_cache_dir = resolve_path(
        args.xwin_cache_dir
        or os.environ.get("XWIN_CACHE_DIR")
        or str(runner_work_root / "solidcraft-x2w-xwin-cache")
    )
    usd_brep_cache = resolve_path(
        args.usd_brep_cache or str(runner_work_root / "solidcraft-x2w-usd-brep.git")
    )
    workspace_dir = resolve_path(gh_ws_raw) if gh_ws_raw else None
    runner_temp = resolve_path(runner_temp_raw) if runner_temp_raw else None

    diag_dir: Path | None = None
    if args.runner_diag_dir:
        diag_dir = resolve_path(args.runner_diag_dir)
    elif runner_ws_raw:
        candidate = resolve_path(runner_ws_raw).parent.parent / "_diag"
        if candidate.is_dir():
            diag_dir = candidate

    cargo_home = resolve_path(
        args.cargo_home or os.environ.get("CARGO_HOME") or str(home_dir / ".cargo")
    )
    rustup_home = resolve_path(
        args.rustup_home or os.environ.get("RUSTUP_HOME") or str(home_dir / ".rustup")
    )
    tmp_dir = resolve_path(args.tmp_dir) if args.tmp_dir else Path("/tmp")

    return RunnerPaths(
        target_dir=target_dir,
        sccache_dir=sccache_dir,
        legacy_sccache_dir=legacy_sccache,
        xwin_cache_dir=xwin_cache_dir,
        usd_brep_cache=usd_brep_cache,
        workspace_dir=workspace_dir,
        runner_temp=runner_temp,
        runner_diag_dir=diag_dir,
        cargo_home=cargo_home,
        rustup_home=rustup_home,
        tmp_dir=tmp_dir,
        home_dir=home_dir,
    )


def print_breakdown(paths: RunnerPaths, fs_usage: DiskUsage, cfg: BudgetConfig, label: str) -> None:
    pct = (fs_usage.used / fs_usage.total * 100.0) if fs_usage.total > 0 else 0.0
    print(f"=== Runner Disk Usage ({label}) ===")
    print(
        f"Filesystem: used {fmt_bytes(fs_usage.used)} / {fmt_bytes(fs_usage.total)} "
        f"({pct:.1f}%), free {fmt_bytes(fs_usage.free)}"
    )
    print(
        f"Budget:     hard ceiling {fmt_bytes(cfg.max_used_bytes)}, "
        f"{cfg.phase} target {fmt_bytes(cfg.phase_target_bytes)}, "
        f"target-dir cap {fmt_bytes(cfg.target_dir_max_bytes)}"
    )
    rows: list[tuple[str, Path | None]] = [
        ("CARGO_TARGET_DIR", paths.target_dir),
        ("SCCACHE_DIR", paths.sccache_dir),
        ("Legacy ~/.cache/sccache", paths.legacy_sccache_dir),
        ("XWIN_CACHE_DIR", paths.xwin_cache_dir),
        ("usd-brep.git", paths.usd_brep_cache),
        ("CARGO_HOME", paths.cargo_home),
        ("RUSTUP_HOME", paths.rustup_home),
        ("Runner _diag", paths.runner_diag_dir),
        ("GITHUB_WORKSPACE", paths.workspace_dir),
    ]
    for name, p in rows:
        if p is None or not p.exists():
            continue
        print(f"  {name:<24} {fmt_bytes(dir_size(p)):>24}  ({p})")
    if paths.target_dir.is_dir():
        sub_sizes: list[tuple[int, str]] = []
        try:
            for child in paths.target_dir.iterdir():
                if child.is_dir() and not child.is_symlink():
                    sub_sizes.append((dir_size(child), child.name))
        except OSError:
            pass
        sub_sizes.sort(reverse=True)
        if sub_sizes:
            print("  CARGO_TARGET_DIR breakdown:")
            for sz, name in sub_sizes[:10]:
                print(f"    - {name:<26} {fmt_bytes(sz)}")


def warn_external_usage(paths: RunnerPaths, fs_usage: DiskUsage, cfg: BudgetConfig) -> None:
    print(
        f"::warning::Self-hosted runner disk usage is still {fmt_bytes(fs_usage.used)} "
        f"(above {fmt_bytes(cfg.max_used_bytes)} cap) after clearing all runner-owned caches. "
        "Non-runner files on the host are consuming the remaining space."
    )
    candidates: list[Path] = []
    for base in {paths.home_dir, paths.target_dir.parent}:
        if not base.is_dir():
            continue
        try:
            for child in base.iterdir():
                if not child.is_symlink():
                    candidates.append(child)
        except OSError:
            pass
    sized = sorted(((dir_size(p), p) for p in candidates), reverse=True)
    for sz, p in sized[:10]:
        if sz >= 100 * 1024 * 1024:
            print(f"  [top entry] {fmt_bytes(sz):>24}  {p}")


def enforce_disk_budget(
    paths: RunnerPaths,
    cfg: BudgetConfig,
    *,
    now: float | None = None,
    fs_usage_fn: Callable[[Path], DiskUsage] = read_fs_usage,
    stop_sccache_fn: Callable[[], None] = stop_sccache,
    rustup_run_fn: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
) -> tuple[int, list[str]]:
    """Run hygiene + tiered cleanup to keep disk usage under budget.

    Returns `(exit_code, actions_taken)`.
    """
    ts = time.time() if now is None else now
    actions: list[str] = []

    before = fs_usage_fn(paths.target_dir)
    print_breakdown(paths, before, cfg, f"before {cfg.phase}")
    if cfg.phase == "report":
        return 0, actions

    def effective_fs_target(u: DiskUsage) -> int:
        by_free = max(0, u.total - cfg.min_free_bytes) if u.total > 0 else cfg.phase_target_bytes
        return min(cfg.phase_target_bytes, by_free)

    def fs_over_budget() -> bool:
        u = fs_usage_fn(paths.target_dir)
        return u.used > effective_fs_target(u)

    def target_dir_over_budget() -> bool:
        return dir_size(paths.target_dir) > cfg.target_dir_max_bytes

    def needs_more_cleanup(include_target_cap: bool = True) -> bool:
        if fs_over_budget():
            return True
        if include_target_cap and target_dir_over_budget():
            return True
        return False

    # ------------------------------------------------------------------
    # Phase A: Unconditional hygiene (zero warm-cache penalty)
    # ------------------------------------------------------------------
    if paths.workspace_dir is not None:
        ws_cleanup = [
            paths.workspace_dir / "target",
            paths.workspace_dir / "dist",
            paths.workspace_dir / "solidcore" / "bin",
        ]
        if cfg.phase == "post":
            ws_cleanup.append(paths.workspace_dir / "solidcore" / "upstream")
        for p in ws_cleanup:
            if remove_path(p, paths.home_dir):
                actions.append(f"removed workspace artifact {p.name}")

    if cfg.phase == "post" and paths.runner_temp is not None:
        for name in ("xdg-data", "xdg-cache", "solidcraft-imports", "x2w-check.log"):
            p = paths.runner_temp / name
            if remove_path(p, paths.home_dir):
                actions.append(f"removed runner_temp/{name}")

    inc_dirs = find_incremental_dirs(paths.target_dir)
    if inc_dirs:
        for inc in inc_dirs:
            remove_path(inc, paths.home_dir)
        actions.append(f"removed {len(inc_dirs)} Cargo incremental dir(s)")

    if paths.legacy_sccache_dir is not None and paths.legacy_sccache_dir.exists():
        stop_sccache_fn()
        if remove_path(paths.legacy_sccache_dir, paths.home_dir):
            actions.append(f"removed legacy sccache dir {paths.legacy_sccache_dir}")

    diag_removed = prune_diag_logs(paths.runner_diag_dir, paths.home_dir, ts)
    if diag_removed:
        actions.append(f"pruned {diag_removed} old runner _diag log(s)")

    tmp_removed = prune_user_tmp(paths.tmp_dir, paths.home_dir, ts)
    if tmp_removed:
        actions.append(f"pruned {tmp_removed} stale /tmp entry(ies)")

    dup_bins = prune_duplicate_test_binaries(paths.target_dir, paths.home_dir, ts)
    if dup_bins:
        actions.append(f"pruned {dup_bins} stale duplicate test binary file(s)")

    # ------------------------------------------------------------------
    # Phase B: Progressive tiered budget enforcement
    # ------------------------------------------------------------------
    if needs_more_cleanup():
        # Tier 1: Scratch & age-based sweep inside CARGO_TARGET_DIR.
        for sub in ("tmp", "nextest"):
            if remove_path(paths.target_dir / sub, paths.home_dir):
                actions.append(f"removed target/{sub}")
        for hours in (48, 24, 6):
            if not needs_more_cleanup():
                break
            removed = prune_files_older_than(paths.target_dir, paths.home_dir, hours * 3600, ts)
            if removed:
                actions.append(f"swept {removed} target file(s) older than {hours}h")

    if needs_more_cleanup():
        # Tier 2: Remove inactive Cargo profile directories one by one.
        profiles = (
            RELEASE_INACTIVE_PROFILES if cfg.job_kind == "release" else CHECK_INACTIVE_PROFILES
        )
        for profile in profiles:
            if not needs_more_cleanup():
                break
            p = paths.target_dir / profile
            if remove_path(p, paths.home_dir):
                actions.append(f"removed inactive target profile {profile}")

    if needs_more_cleanup(include_target_cap=False):
        # Tier 3: Cargo download caches and unused rustup toolchains.
        for rel in (("registry", "cache"), ("git", "checkouts")):
            if not fs_over_budget():
                break
            p = paths.cargo_home.joinpath(*rel)
            if remove_path(p, paths.home_dir):
                actions.append(f"removed ~/.cargo/{'/'.join(rel)}")
        if fs_over_budget():
            removed_tc = prune_unused_rustup_toolchains(paths.workspace_dir, run_cmd=rustup_run_fn)
            if removed_tc:
                actions.append(f"uninstalled unused rustup toolchain(s): {', '.join(removed_tc)}")

    if needs_more_cleanup():
        # Tier 4: Reset remaining CARGO_TARGET_DIR (one cold build, still backed by sccache).
        if clear_dir_contents(paths.target_dir, paths.home_dir):
            actions.append("cleared CARGO_TARGET_DIR")

    if fs_over_budget():
        # Tier 5: Clear sccache directory.
        stop_sccache_fn()
        if clear_dir_contents(paths.sccache_dir, paths.home_dir):
            actions.append("cleared SCCACHE_DIR")

    if fs_over_budget():
        # Tier 6: Last-resort caches (ordered to keep current job's auxiliary cache last).
        last_resort: list[tuple[str, Path]] = [
            ("~/.cargo/registry/src", paths.cargo_home / "registry" / "src"),
            ("usd-brep.git", paths.usd_brep_cache),
            ("XWIN_CACHE_DIR", paths.xwin_cache_dir),
        ]
        if cfg.job_kind == "check":
            last_resort = [
                ("XWIN_CACHE_DIR", paths.xwin_cache_dir),
                ("~/.cargo/registry/src", paths.cargo_home / "registry" / "src"),
                ("usd-brep.git", paths.usd_brep_cache),
            ]
        for label, p in last_resort:
            if not fs_over_budget():
                break
            if remove_path(p, paths.home_dir):
                actions.append(f"removed last-resort cache {label}")

    after = fs_usage_fn(paths.target_dir)
    if actions:
        print("Cleanup actions taken:")
        for act in actions:
            print(f"  - {act}")
    else:
        print("No cleanup needed; disk usage is already within budget.")
    print_breakdown(paths, after, cfg, f"after {cfg.phase}")

    if after.used > cfg.max_used_bytes:
        warn_external_usage(paths, after, cfg)
    if cfg.phase == "pre" and after.total > 0 and after.free < cfg.critical_free_bytes:
        print(
            f"::error::Only {fmt_bytes(after.free)} free after clearing all runner caches "
            f"(minimum required: {fmt_bytes(cfg.critical_free_bytes)}).",
            file=sys.stderr,
        )
        return 1, actions
    return 0, actions


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["pre", "post", "report"], default="pre")
    ap.add_argument("--job-kind", choices=["check", "release"], default="check")
    ap.add_argument("--max-used-gb", type=float, default=None)
    ap.add_argument("--pre-target-gb", type=float, default=None)
    ap.add_argument("--post-target-gb", type=float, default=None)
    ap.add_argument("--target-dir-max-gb", type=float, default=None)
    ap.add_argument("--min-free-gb", type=float, default=None)
    ap.add_argument("--critical-free-gb", type=float, default=None)
    ap.add_argument("--target-dir", default=None)
    ap.add_argument("--sccache-dir", default=None)
    ap.add_argument("--xwin-cache-dir", default=None)
    ap.add_argument("--usd-brep-cache", default=None)
    ap.add_argument("--workspace-dir", default=None)
    ap.add_argument("--runner-workspace", default=None)
    ap.add_argument("--runner-temp", default=None)
    ap.add_argument("--runner-diag-dir", default=None)
    ap.add_argument("--cargo-home", default=None)
    ap.add_argument("--rustup-home", default=None)
    ap.add_argument("--tmp-dir", default=None)
    ap.add_argument("--home-dir", default=None)
    return ap.parse_args(list(argv) if argv is not None else None)


def build_config(args: argparse.Namespace) -> BudgetConfig:
    max_used_gb = (
        args.max_used_gb
        if args.max_used_gb is not None
        else env_float("RUNNER_MAX_DISK_USED_GB", DEFAULT_MAX_USED_GB)
    )
    pre_target_gb = (
        args.pre_target_gb
        if args.pre_target_gb is not None
        else env_float("RUNNER_PRE_TARGET_USED_GB", min(DEFAULT_PRE_TARGET_GB, max_used_gb * 0.7))
    )
    post_target_gb = (
        args.post_target_gb
        if args.post_target_gb is not None
        else env_float("RUNNER_POST_TARGET_USED_GB", min(DEFAULT_POST_TARGET_GB, max_used_gb * 0.88))
    )
    default_td_gb = (
        DEFAULT_TARGET_DIR_POST_MAX_GB if args.phase == "post" else DEFAULT_TARGET_DIR_PRE_MAX_GB
    )
    target_dir_max_gb = (
        args.target_dir_max_gb
        if args.target_dir_max_gb is not None
        else env_float("RUNNER_TARGET_DIR_MAX_GB", min(default_td_gb, max_used_gb * 0.55))
    )
    min_free_gb = (
        args.min_free_gb
        if args.min_free_gb is not None
        else env_float("RUNNER_MIN_FREE_GB", DEFAULT_MIN_FREE_GB)
    )
    critical_free_gb = (
        args.critical_free_gb
        if args.critical_free_gb is not None
        else env_float("RUNNER_CRITICAL_FREE_GB", DEFAULT_CRITICAL_FREE_GB)
    )
    phase_target_gb = post_target_gb if args.phase == "post" else pre_target_gb
    # Never allow phase target to exceed max_used_gb.
    phase_target_gb = min(phase_target_gb, max_used_gb)
    return BudgetConfig(
        phase=args.phase,
        job_kind=args.job_kind,
        max_used_bytes=int(max_used_gb * GB),
        phase_target_bytes=int(phase_target_gb * GB),
        target_dir_max_bytes=int(target_dir_max_gb * GB),
        min_free_bytes=int(min_free_gb * GB),
        critical_free_bytes=int(critical_free_gb * GB),
    )


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    paths = detect_paths(args)
    cfg = build_config(args)
    code, _ = enforce_disk_budget(paths, cfg)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
