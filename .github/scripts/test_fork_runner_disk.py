#!/usr/bin/env python3
"""Unit tests for .github/scripts/fork_runner_disk.py."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fork_runner_disk as disk  # noqa: E402


def write_bytes(path: Path, size: int, mtime: float | None = None, executable: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    if executable:
        path.chmod(path.stat().st_mode | 0o111)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


class SimulatedVolume:
    """Tracks simulated filesystem usage based on real directory sizes under a sandbox root."""

    def __init__(self, root: Path, total_bytes: int, base_used_bytes: int, scale: int = 1) -> None:
        self.root = root
        self.total_bytes = total_bytes
        self.base_used_bytes = base_used_bytes
        self.scale = scale

    def __call__(self, _path: Path) -> disk.DiskUsage:
        managed = disk.dir_size(self.root) * self.scale
        used = min(self.total_bytes, self.base_used_bytes + managed)
        free = max(0, self.total_bytes - used)
        return disk.DiskUsage(total=self.total_bytes, used=used, free=free)


class ForkRunnerDiskTests(unittest.TestCase):
    def make_env(self, tmp: Path) -> disk.RunnerPaths:
        home = tmp / "home" / "ghrunner"
        work = home / "actions-runner" / "_work"
        ws = work / "solidcraft-rapid" / "solidcraft-rapid"
        runner_temp = work / "_temp"
        diag = home / "actions-runner" / "_diag"
        tmp_dir = tmp / "runner-tmp"
        for d in (home, work, ws, runner_temp, diag, tmp_dir):
            d.mkdir(parents=True, exist_ok=True)
        return disk.RunnerPaths(
            target_dir=work / "solidcraft-x2w-target",
            sccache_dir=work / "solidcraft-x2w-sccache",
            legacy_sccache_dir=home / ".cache" / "sccache",
            xwin_cache_dir=work / "solidcraft-x2w-xwin-cache",
            usd_brep_cache=work / "solidcraft-x2w-usd-brep.git",
            workspace_dir=ws,
            runner_temp=runner_temp,
            runner_diag_dir=diag,
            cargo_home=home / ".cargo",
            rustup_home=home / ".rustup",
            tmp_dir=tmp_dir,
            home_dir=home,
        )

    def test_hygiene_cleans_dead_artifacts_and_preserves_warm_cache(self) -> None:
        now = 2_000_000_000.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = self.make_env(root)

            # Workspace leftovers.
            write_bytes(paths.workspace_dir / "target" / "xtask-shared-target" / "a.bin", 4096)
            write_bytes(paths.workspace_dir / "dist" / "release" / "pkg.zip", 4096)
            write_bytes(paths.workspace_dir / "solidcore" / "upstream" / "test.usd", 4096)
            write_bytes(paths.runner_temp / "xdg-cache" / "foo", 4096)

            # Dead incremental dirs at multiple depths.
            write_bytes(paths.target_dir / "ci" / "incremental" / "s1.bin", 4096)
            write_bytes(paths.target_dir / "clippy" / "ci" / "incremental" / "s2.bin", 4096)
            write_bytes(paths.target_dir / "x86_64-pc-windows-msvc" / "release" / "incremental" / "s3.bin", 4096)

            # Active rlib must stay untouched when under budget.
            active_rlib = write_bytes(paths.target_dir / "ci" / "deps" / "libserde-0123456789abcdef.rlib", 4096, mtime=now - 10 * 86400)

            # Legacy duplicate sccache vs active sccache.
            write_bytes(paths.legacy_sccache_dir / "old_entry", 4096)
            active_sccache = write_bytes(paths.sccache_dir / "live_entry", 4096)

            # Runner _diag logs: old deleted, recent kept.
            old_diag = write_bytes(paths.runner_diag_dir / "Worker_old.log", 1024, mtime=now - 5 * 86400)
            fresh_diag = write_bytes(paths.runner_diag_dir / "Worker_now.log", 1024, mtime=now - 60)

            # Duplicate test executables: keep newest 2 hashes, prune older ones (>6h old).
            bin_new1 = write_bytes(paths.target_dir / "ci" / "deps" / "engine_tests-1111111111111111", 4096, mtime=now - 100, executable=True)
            bin_new2 = write_bytes(paths.target_dir / "ci" / "deps" / "engine_tests-2222222222222222", 4096, mtime=now - 200, executable=True)
            bin_old = write_bytes(paths.target_dir / "ci" / "deps" / "engine_tests-3333333333333333", 4096, mtime=now - 10 * 3600, executable=True)
            bin_old_d = write_bytes(paths.target_dir / "ci" / "deps" / "engine_tests-3333333333333333.d", 128, mtime=now - 10 * 3600)

            # Stale vs recent /tmp entry.
            stale_tmp = write_bytes(paths.tmp_dir / "solidcraft-test-old", 1024, mtime=now - 48 * 3600)
            fresh_tmp = write_bytes(paths.tmp_dir / "solidcraft-test-new", 1024, mtime=now - 60)
            protected_tmp = write_bytes(paths.tmp_dir / ".X11-unix-fake", 1024, mtime=now - 48 * 3600)

            stopped = []
            cfg = disk.BudgetConfig(
                phase="pre",
                job_kind="check",
                max_used_bytes=200 * disk.GB,
                phase_target_bytes=135 * disk.GB,
                target_dir_max_bytes=90 * disk.GB,
                min_free_bytes=30 * disk.GB,
                critical_free_bytes=10 * disk.GB,
            )
            vol = SimulatedVolume(root, total_bytes=1000 * disk.GB, base_used_bytes=50 * disk.GB)
            code, _ = disk.enforce_disk_budget(
                paths, cfg, now=now, fs_usage_fn=vol, stop_sccache_fn=lambda: stopped.append(1)
            )
            self.assertEqual(code, 0)
            self.assertEqual(len(stopped), 1)
            self.assertFalse((paths.workspace_dir / "target").exists())
            self.assertFalse((paths.workspace_dir / "dist").exists())
            # solidcore/upstream and runner_temp are kept during pre-phase (cleaned in post).
            self.assertTrue((paths.workspace_dir / "solidcore" / "upstream").exists())
            self.assertTrue((paths.runner_temp / "xdg-cache").exists())

            self.assertFalse((paths.target_dir / "ci" / "incremental").exists())
            self.assertFalse((paths.target_dir / "clippy" / "ci" / "incremental").exists())
            self.assertFalse((paths.target_dir / "x86_64-pc-windows-msvc" / "release" / "incremental").exists())
            self.assertTrue(active_rlib.exists())

            self.assertFalse(paths.legacy_sccache_dir.exists())
            self.assertTrue(active_sccache.exists())

            self.assertFalse(old_diag.exists())
            self.assertTrue(fresh_diag.exists())

            self.assertTrue(bin_new1.exists())
            self.assertTrue(bin_new2.exists())
            self.assertFalse(bin_old.exists())
            self.assertFalse(bin_old_d.exists())

            self.assertFalse(stale_tmp.exists())
            self.assertTrue(fresh_tmp.exists())
            self.assertTrue(protected_tmp.exists())

            # Post phase cleans solidcore/upstream and runner_temp caches.
            post_cfg = disk.BudgetConfig(
                phase="post",
                job_kind="check",
                max_used_bytes=200 * disk.GB,
                phase_target_bytes=175 * disk.GB,
                target_dir_max_bytes=115 * disk.GB,
                min_free_bytes=30 * disk.GB,
                critical_free_bytes=10 * disk.GB,
            )
            code2, _ = disk.enforce_disk_budget(
                paths, post_cfg, now=now, fs_usage_fn=vol, stop_sccache_fn=lambda: stopped.append(1)
            )
            self.assertEqual(code2, 0)
            self.assertFalse((paths.workspace_dir / "solidcore" / "upstream").exists())
            self.assertFalse((paths.runner_temp / "xdg-cache").exists())

    def test_progressive_tiers_stop_as_soon_as_under_budget(self) -> None:
        now = 2_000_000_000.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = self.make_env(root)

            # Scale 1 MiB on disk -> 10 GiB simulated so we can test realistic 200 GB budgets quickly.
            scale = 10_000
            mib = 1024 * 1024
            # 60 GB inactive windows release profile, 50 GB active ci profile, 20 GB sccache.
            win_art = write_bytes(paths.target_dir / "x86_64-pc-windows-msvc" / "release" / "app.exe", 6 * mib, mtime=now - 60)
            ci_art = write_bytes(paths.target_dir / "ci" / "deps" / "libengine-0123456789abcdef.rlib", 5 * mib, mtime=now - 60)
            sccache_art = write_bytes(paths.sccache_dir / "obj", 2 * mib, mtime=now - 60)

            # Base OS = 40 GB; total starts at ~170 GB (> 135 GB pre target, target_dir ~110 GB > 90 GB).
            vol = SimulatedVolume(root, total_bytes=1000 * disk.GB, base_used_bytes=40 * disk.GB, scale=scale)
            cfg = disk.BudgetConfig(
                phase="pre",
                job_kind="check",
                max_used_bytes=200 * disk.GB,
                phase_target_bytes=135 * disk.GB,
                target_dir_max_bytes=90 * disk.GB,
                min_free_bytes=30 * disk.GB,
                critical_free_bytes=10 * disk.GB,
            )
            code, actions = disk.enforce_disk_budget(
                paths, cfg, now=now, fs_usage_fn=vol, stop_sccache_fn=lambda: None
            )
            self.assertEqual(code, 0)
            # Removing the inactive Windows release profile brings usage to ~110 GB (<= 135 GB),
            # so active `ci/` and `sccache/` MUST be preserved!
            self.assertFalse(win_art.exists())
            self.assertTrue(ci_art.exists())
            self.assertTrue(sccache_art.exists())
            self.assertLessEqual(vol(paths.target_dir).used, cfg.phase_target_bytes)
            self.assertTrue(any("x86_64-pc-windows-msvc" in a for a in actions))

    def test_release_job_drops_ci_profiles_before_windows_target(self) -> None:
        now = 2_000_000_000.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = self.make_env(root)

            scale = 10_000
            mib = 1024 * 1024
            ci_art = write_bytes(paths.target_dir / "ci" / "deps" / "test.rlib", 6 * mib, mtime=now - 60)
            win_art = write_bytes(paths.target_dir / "x86_64-pc-windows-msvc" / "release" / "solidcraft.exe", 4 * mib, mtime=now - 60)

            vol = SimulatedVolume(root, total_bytes=1000 * disk.GB, base_used_bytes=70 * disk.GB, scale=scale)
            cfg = disk.BudgetConfig(
                phase="pre",
                job_kind="release",
                max_used_bytes=200 * disk.GB,
                phase_target_bytes=135 * disk.GB,
                target_dir_max_bytes=90 * disk.GB,
                min_free_bytes=30 * disk.GB,
                critical_free_bytes=10 * disk.GB,
            )
            code, _ = disk.enforce_disk_budget(
                paths, cfg, now=now, fs_usage_fn=vol, stop_sccache_fn=lambda: None
            )
            self.assertEqual(code, 0)
            self.assertFalse(ci_art.exists())
            self.assertTrue(win_art.exists())

    def test_target_dir_cap_enforced_even_when_total_fs_is_below_200gb(self) -> None:
        now = 2_000_000_000.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = self.make_env(root)

            # Real bytes without scaling, with small target_dir_max_bytes = 500 KB.
            old_file = write_bytes(paths.target_dir / "ci" / "deps" / "old.rlib", 400_000, mtime=now - 72 * 3600)
            new_file = write_bytes(paths.target_dir / "ci" / "deps" / "new.rlib", 200_000, mtime=now - 60)

            vol = SimulatedVolume(root, total_bytes=1000 * disk.GB, base_used_bytes=20 * disk.GB, scale=1)
            cfg = disk.BudgetConfig(
                phase="pre",
                job_kind="check",
                max_used_bytes=200 * disk.GB,
                phase_target_bytes=135 * disk.GB,
                target_dir_max_bytes=500_000,
                min_free_bytes=30 * disk.GB,
                critical_free_bytes=10 * disk.GB,
            )
            code, _ = disk.enforce_disk_budget(
                paths, cfg, now=now, fs_usage_fn=vol, stop_sccache_fn=lambda: None
            )
            self.assertEqual(code, 0)
            self.assertFalse(old_file.exists())
            self.assertTrue(new_file.exists())

    def _no_rustup(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def test_min_free_floor_on_small_disk_and_critical_failure(self) -> None:
        now = 2_000_000_000.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = self.make_env(root)
            write_bytes(paths.target_dir / "ci" / "a.bin", 4096, mtime=now - 60)
            write_bytes(paths.sccache_dir / "obj", 4096, mtime=now - 60)
            write_bytes(paths.xwin_cache_dir / "sdk.lib", 4096, mtime=now - 60)

            # Small 100 GB disk with 95 GB used by external non-runner files -> only 5 GB free (< 10 GB critical).
            vol = SimulatedVolume(root, total_bytes=100 * disk.GB, base_used_bytes=95 * disk.GB)
            cfg = disk.BudgetConfig(
                phase="pre",
                job_kind="check",
                max_used_bytes=200 * disk.GB,
                phase_target_bytes=135 * disk.GB,
                target_dir_max_bytes=90 * disk.GB,
                min_free_bytes=30 * disk.GB,
                critical_free_bytes=10 * disk.GB,
            )
            code, actions = disk.enforce_disk_budget(
                paths,
                cfg,
                now=now,
                fs_usage_fn=vol,
                stop_sccache_fn=lambda: None,
                rustup_run_fn=self._no_rustup,
            )
            self.assertEqual(code, 1)
            self.assertFalse((paths.target_dir / "ci").exists())
            self.assertFalse((paths.sccache_dir / "obj").exists())
            self.assertFalse(paths.xwin_cache_dir.exists())
            self.assertTrue(any("cleared SCCACHE_DIR" in a for a in actions))
            self.assertTrue(any("XWIN_CACHE_DIR" in a for a in actions))

            # Post phase never fails the job even if external usage is high.
            post_cfg = disk.BudgetConfig(
                phase="post",
                job_kind="check",
                max_used_bytes=200 * disk.GB,
                phase_target_bytes=175 * disk.GB,
                target_dir_max_bytes=115 * disk.GB,
                min_free_bytes=30 * disk.GB,
                critical_free_bytes=10 * disk.GB,
            )
            post_code, _ = disk.enforce_disk_budget(
                paths,
                post_cfg,
                now=now,
                fs_usage_fn=vol,
                stop_sccache_fn=lambda: None,
                rustup_run_fn=self._no_rustup,
            )
            self.assertEqual(post_code, 0)

    def test_report_phase_never_deletes_anything(self) -> None:
        now = 2_000_000_000.0
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = self.make_env(root)
            inc = write_bytes(paths.target_dir / "ci" / "incremental" / "s1.bin", 4096)
            vol = SimulatedVolume(root, total_bytes=1000 * disk.GB, base_used_bytes=250 * disk.GB)
            cfg = disk.BudgetConfig(
                phase="report",
                job_kind="check",
                max_used_bytes=200 * disk.GB,
                phase_target_bytes=135 * disk.GB,
                target_dir_max_bytes=90 * disk.GB,
                min_free_bytes=30 * disk.GB,
                critical_free_bytes=10 * disk.GB,
            )
            code, actions = disk.enforce_disk_budget(
                paths, cfg, now=now, fs_usage_fn=vol, stop_sccache_fn=lambda: None, rustup_run_fn=self._no_rustup
            )
            self.assertEqual(code, 0)
            self.assertEqual(actions, [])
            self.assertTrue(inc.exists())

    def test_unused_rustup_toolchain_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "repo"
            (ws / "solidcore").mkdir(parents=True)
            (ws / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.99.1"\n', encoding="utf-8")
            (ws / "solidcore" / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.99.1"\n', encoding="utf-8")

            calls: list[list[str]] = []

            def fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
                calls.append(cmd)
                if cmd[:3] == ["rustup", "toolchain", "list"]:
                    stdout = "\n".join([
                        "stable-x86_64-unknown-linux-gnu (default)",
                        "1.97.0-x86_64-unknown-linux-gnu",
                        "1.98.0-x86_64-unknown-linux-gnu",
                        "1.99.1-x86_64-unknown-linux-gnu (active, overridden by 'rust-toolchain.toml')",
                    ])
                    return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            removed = disk.prune_unused_rustup_toolchains(ws, run_cmd=fake_run)
            self.assertEqual(
                removed,
                ["1.97.0-x86_64-unknown-linux-gnu", "1.98.0-x86_64-unknown-linux-gnu"],
            )
            self.assertIn(["rustup", "toolchain", "uninstall", "1.97.0-x86_64-unknown-linux-gnu"], calls)
            self.assertIn(["rustup", "toolchain", "uninstall", "1.98.0-x86_64-unknown-linux-gnu"], calls)

    def test_safety_guards_refuse_root_and_home(self) -> None:
        home = Path("/home/ghrunner")
        self.assertFalse(disk.is_safe_to_delete(Path("/"), home))
        self.assertFalse(disk.is_safe_to_delete(Path("/home"), home))
        self.assertFalse(disk.is_safe_to_delete(home, home))
        self.assertFalse(disk.is_safe_to_delete(Path("/tmp"), home))
        self.assertTrue(disk.is_safe_to_delete(Path("/home/ghrunner/actions-runner/_work/solidcraft-x2w-target"), home))


if __name__ == "__main__":
    unittest.main()
