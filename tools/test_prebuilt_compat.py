"""CPU-only regression checks for refusing incompatible release binaries."""
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import scaffold

ROOT = Path(__file__).resolve().parent.parent
SUPPORTED = ("8.0", "8.6", "8.9", "9.0")
UNSUPPORTED = ("7.5", "8.7", "9.1", "10.0", "12.0", "99.9")


class PrebuiltCompatibilityTests(unittest.TestCase):
    def test_updater_refuses_before_side_effects(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            engine = repo / "qwen4_fast_iq"
            engine.write_bytes(b"working custom engine")
            for cc in (*UNSUPPORTED, "", "unknown"):
                for argv in ([], ["--force"], ["--check"]):
                    with self.subTest(cc=cc, argv=argv), \
                         patch.object(scaffold, "_detect_doctor_gpu", return_value={"kind": "cuda", "cc_raw": cc, "iq_prebuilt_compatible": True}), \
                         patch.object(scaffold.urllib.request, "urlopen") as network, \
                         patch.object(scaffold, "stop_daemon") as stop, \
                         patch.object(scaffold, "probe_qwen4_health") as probe, \
                         patch.object(scaffold, "_save_json") as save, \
                         patch.object(scaffold, "_safe_extract_archive") as extract, \
                         self.assertRaises(SystemExit) as exc:
                        scaffold.cmd_update(repo, argv)
                    self.assertIn("Existing engine and daemon are unchanged", str(exc.exception))
                    for action in (network, stop, probe, save, extract):
                        action.assert_not_called()
                    self.assertEqual(engine.read_bytes(), b"working custom engine")
                    self.assertEqual(list(repo.iterdir()), [engine])

    def test_supported_updater_reaches_asset_selection(self):
        class GatePassed(Exception):
            pass
        for cc in SUPPORTED:
            with self.subTest(cc=cc), \
                 patch.object(scaffold.subprocess, "check_output", return_value=f"0, Fixture GPU, 0, 24576, {cc}, fixture-driver"), \
                 patch.object(scaffold, "_platform_release_asset_name", side_effect=GatePassed), \
                 self.assertRaises(GatePassed):
                scaffold.cmd_update(ROOT, [])

    def test_non_cuda_detection_is_refused(self):
        for gpu in ({"kind": "none"}, {"kind": "metal"}):
            with patch.object(scaffold, "_detect_doctor_gpu", return_value=gpu), self.assertRaises(SystemExit):
                scaffold.cmd_update(ROOT, [])

    def test_mixed_inventory_and_masks_cannot_bypass_updater(self):
        inventory = "0, Fixture GPU, 0, 16384, 12.0, fixture-driver\n1, Fixture GPU, 0, 24576, 8.6, fixture-driver"
        for mask in ("", "0", "1", "GPU-fixture-unsupported"):
            with self.subTest(mask=mask), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": mask}), \
                 patch.object(scaffold.subprocess, "check_output", return_value=inventory), \
                 patch.object(scaffold.urllib.request, "urlopen") as network, \
                 patch.object(scaffold, "stop_daemon") as stop, self.assertRaises(SystemExit):
                scaffold.cmd_update(ROOT, ["--force"])
            network.assert_not_called()
            stop.assert_not_called()

    def test_quoted_tilde_model_directory_selects_existing_iq3(self):
        with tempfile.TemporaryDirectory() as td:
            models = Path(td) / "models with spaces"
            (models / "iq3_xxs").mkdir(parents=True)
            (models / "iq3_xxs/qwen4_iq.q4iq").touch()
            with patch.object(os.path, "expanduser", return_value=td):
                track = scaffold._resolve_iq_track("auto", {"vram_total_mb": 24576}, Path("~/models with spaces"))
            self.assertEqual(track, "iq3_xxs")

    def test_release_targets_match_supported_architectures(self):
        workflow = (ROOT / ".github/workflows/build-release.yml").read_text()
        targets = set(re.findall(r"code=sm_(\d+)", workflow))
        self.assertEqual(targets, {cc.replace(".", "") for cc in SUPPORTED})

    def test_workflows_pin_single_cuda_13_5_toolchain(self):
        compile75 = (ROOT / ".github/workflows/compile-iq-sm75.yml").read_text()
        extended = (ROOT / ".github/workflows/compile-iq-extended.yml").read_text()
        release = (ROOT / ".github/workflows/build-release.yml").read_text()
        for name, text in (("compile-iq-sm75", compile75),
                           ("compile-iq-extended", extended),
                           ("build-release", release)):
            with self.subTest(workflow=name):
                self.assertNotIn("12.8", text)
                self.assertNotIn("cu12", text)
        self.assertEqual(compile75.count("nvidia/cuda:13.5.1-devel-ubuntu22.04"), 2)
        self.assertEqual(extended.count("nvidia/cuda:13.5.1-devel-ubuntu22.04"), 1)
        self.assertEqual(release.count("nvidia/cuda:13.5.1-devel-ubuntu22.04"), 1)
        self.assertIn("cuda_13.5.1_windows_x86_64_network.exe", release)
        self.assertIn('"nvcc_13.5"', release)
        self.assertIn('"cudart_13.5"', release)
        self.assertIn('Join-Path $cudaBin "x64"', release)
        self.assertIn("Required CUDA 13 runtime DLL not found", release)

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_deploy_exports_cuda_wheel_library_path(self):
        source = (ROOT / "deploy.sh").read_text()
        start = source.index("# --- CUDA runtime wheel fallback")
        end = source.index("# --- End CUDA runtime wheel fallback ---") + len("# --- End CUDA runtime wheel fallback ---")
        snippet = source[start:end]
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            fake_py = temp / "python"
            fake_py.write_text('#!/bin/sh\nif [ "$1" = "-c" ]; then printf "%s" "$Q4SM_WHEEL_DIRS"; fi\n')
            fake_py.chmod(0o755)
            script = temp / "run.sh"
            script.write_text(
                "set -euo pipefail\n" + snippet +
                '\nexport_cuda_wheel_library_path "$1"\nprintf "%s" "${LD_LIBRARY_PATH:-}"\n')
            for existing, expected in (
                ("", "/w/cublas/lib:/w/cudart/lib"),
                ("/opt/cuda/lib", "/w/cublas/lib:/w/cudart/lib:/opt/cuda/lib"),
            ):
                with self.subTest(existing=existing):
                    env = dict(os.environ, Q4SM_WHEEL_DIRS="/w/cublas/lib:/w/cudart/lib",
                               LD_LIBRARY_PATH=existing)
                    result = subprocess.run(["bash", str(script), str(fake_py)], env=env,
                                            text=True, capture_output=True, timeout=15)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout, expected)

    def test_scaffold_runtime_provisioning_uses_ldd_major(self):
        missing_13 = "libcublas.so.13 => not found\nlibcudart.so.13 => not found\n"
        missing_12 = "libcublas.so.12 => not found\nlibcudart.so.12 => not found\n"
        resolved = "libcublas.so.13 => /w/lib/libcublas.so.13\nlibcudart.so.13 => /w/lib/libcudart.so.13\n"
        ok = subprocess.CompletedProcess([], 0, "", "")
        cases = [
            ("cuda13", [missing_13, resolved], ["nvidia-cublas", "nvidia-cuda-runtime"]),
            ("cuda12", [missing_12, resolved], ["nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12"]),
            ("already-resolved", [resolved], None),
        ]
        for name, ldd_results, expected in cases:
            with self.subTest(case=name), \
                 patch.object(scaffold, "_cuda_wheel_lib_dirs", return_value=["/w/lib"]), \
                 patch.object(scaffold, "_ldd_output", side_effect=ldd_results), \
                 patch.object(scaffold.subprocess, "run", return_value=ok) as pip_run:
                self.assertTrue(scaffold._ensure_binary_runtime_libs(Path("/tmp/staged_engine")))
                if expected is None:
                    pip_run.assert_not_called()
                else:
                    pip_run.assert_called_once()
                    args = pip_run.call_args.args[0]
                    self.assertIn("-m", args)
                    self.assertIn("pip", args)
                    self.assertEqual(args[-2:], expected)

        with patch.object(scaffold, "_cuda_wheel_lib_dirs", return_value=["/w/lib"]), \
             patch.object(scaffold, "_ldd_output", return_value=missing_13), \
             patch.object(scaffold.subprocess, "run",
                          return_value=subprocess.CompletedProcess([], 1, "", "No matching distribution")):
            self.assertFalse(scaffold._ensure_binary_runtime_libs(Path("/tmp/staged_engine")))

    def _run_scaffold_update(self, provision_ok):
        class Resp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            repo = temp / "repo"
            repo.mkdir()
            engine = repo / "qwen4_fast_iq"
            engine.write_bytes(b"working engine")
            archive = temp / "asset.tar.gz"
            payload = b"new engine"
            with tarfile.open(archive, "w:gz") as tf:
                info = tarfile.TarInfo("qwen4_fast_iq")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            archive_bytes = archive.read_bytes()
            rel = {
                "tag_name": "v9.9.9",
                "published_at": "2026-01-01T00:00:00Z",
                "html_url": "https://example.invalid/releases/v9.9.9",
                "assets": [{
                    "name": "asset.tar.gz",
                    "size": len(archive_bytes),
                    "browser_download_url": "https://example.invalid/asset.tar.gz",
                }],
            }
            events = []
            def fake_urlopen(req, timeout=None):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if url.endswith("/releases/latest"):
                    return Resp(json.dumps(rel).encode())
                return Resp(archive_bytes)
            def fake_stop():
                events.append(("stop", engine.read_bytes()))
                return True
            def fake_provision(candidate):
                events.append(("provision", candidate.read_bytes(), engine.read_bytes()))
                return provision_ok
            state_file = temp / "state.json"
            server_file = temp / "server.json"
            with patch.object(scaffold, "_detect_doctor_gpu",
                              return_value={"kind": "cuda", "cc_raw": "8.6", "iq_prebuilt_compatible": True}), \
                 patch.object(scaffold, "_platform_release_asset_name", return_value="asset.tar.gz"), \
                 patch.object(scaffold, "STATE_FILE", state_file), \
                 patch.object(scaffold, "SERVER_FILE", server_file), \
                 patch.object(scaffold.urllib.request, "urlopen", side_effect=fake_urlopen), \
                 patch.object(scaffold, "probe_qwen4_health", return_value=("qwen4_fast", {"pid": 123})), \
                 patch.object(scaffold, "stop_daemon", side_effect=fake_stop), \
                 patch.object(scaffold, "_ensure_binary_runtime_libs", side_effect=fake_provision):
                if provision_ok:
                    scaffold.cmd_update(repo, [])
                else:
                    with self.assertRaises(SystemExit) as exc:
                        scaffold.cmd_update(repo, [])
                    self.assertIn("Existing engine and daemon are unchanged", str(exc.exception))
            return events, engine.read_bytes(), state_file.exists()

    def test_update_provisions_runtime_before_stopping_and_swapping(self):
        events, engine_bytes, state_exists = self._run_scaffold_update(provision_ok=False)
        self.assertEqual(events, [("provision", b"new engine", b"working engine")])
        self.assertEqual(engine_bytes, b"working engine")
        self.assertFalse(state_exists)

        events, engine_bytes, state_exists = self._run_scaffold_update(provision_ok=True)
        self.assertEqual(events, [
            ("provision", b"new engine", b"working engine"),
            ("stop", b"working engine"),
        ])
        self.assertEqual(engine_bytes, b"new engine")
        self.assertTrue(state_exists)

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_deploy_runtime_wheel_fallback_matches_ldd_major(self):
        source = (ROOT / "deploy.sh").read_text()
        start = source.index("# --- CUDA runtime wheel fallback")
        end = source.index("# --- End CUDA runtime wheel fallback ---") + len("# --- End CUDA runtime wheel fallback ---")
        snippet = source[start:end]
        cases = [
            ("cuda12",
             "libcublas.so.12 => not found\n"
             "libcublasLt.so.12 => not found\n"
             "libcudart.so.12 => not found\n",
             ["nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12"]),
            ("cuda13",
             "libcublas.so.13 => not found\n"
             "libcublasLt.so.13 => not found\n"
             "libcudart.so.13 => not found\n",
             ["nvidia-cublas", "nvidia-cuda-runtime"]),
            ("cuda12-cudart-missing",
             "libcublas.so.12 => /lib/libcublas.so.12\n"
             "libcudart.so.12 => not found\n",
             ["nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12"]),
            ("resolved",
             "libcublas.so.13 => /lib/libcublas.so.13\n"
             "libcudart.so.13 => /lib/libcudart.so.13\n",
             None),
        ]
        for name, ldd_out, expected in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                temp = Path(td)
                target = temp / "qwen4_fast_iq"
                target.write_text("engine")
                target.chmod(0o755)
                fake_ldd = temp / "ldd"
                fake_ldd.write_text('#!/bin/sh\nprintf "%s" "$Q4SM_LDD_OUTPUT"\n')
                fake_ldd.chmod(0o755)
                pip_log = temp / "pip.log"
                fake_py = temp / "python"
                fake_py.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$Q4SM_PIP_LOG"\n')
                fake_py.chmod(0o755)
                script = temp / "run.sh"
                script.write_text(
                    "set -euo pipefail\n" + snippet +
                    '\ninstall_missing_cuda_runtime_wheels "$1" "$2"\n')
                env = dict(os.environ, PATH=str(temp) + os.pathsep + os.environ["PATH"],
                           Q4SM_LDD_OUTPUT=ldd_out, Q4SM_PIP_LOG=str(pip_log))
                result = subprocess.run(["bash", str(script), str(target), str(fake_py)],
                                        env=env, text=True, capture_output=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                logged = pip_log.read_text() if pip_log.exists() else ""
                if expected is None:
                    self.assertEqual(logged, "")
                else:
                    self.assertIn("-m pip install -q --prefer-binary " + " ".join(expected), logged)
                    major = "12" if expected[0].endswith("-cu12") else "13"
                    self.assertIn(f"CUDA {major} runtime wheels", result.stdout)

    def run_installer_prefix(self, powershell=False):
        # Execute only detection/selection, ending before the first install or download.
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            fake = temp / "nvidia-smi"
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$Q4SM_TEST_GPU"\n')
            fake.chmod(0o755)
            if powershell:
                source = (ROOT / "deploy.ps1").read_text(encoding="utf-8-sig")
                prefix = source[source.index("$gpuLines ="):source.index("# 2. Sync launcher")]
                script = temp / "selection.ps1"
                script.write_text("$ErrorActionPreference = 'Stop'\n$nvidiaSmi = '" + str(fake).replace("'", "''") +
                                  "'\ntry {\n" + prefix + '\nWrite-Output "GATE_PASSED"\n} catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }\n')
                command = [shutil.which("pwsh"), "-NoLogo", "-NoProfile", "-File", str(script)]
            else:
                source = (ROOT / "deploy.sh").read_text()
                prefix = source[:source.index("# Resolve shared models directory")]
                prefix = prefix.replace('export PATH="/usr/local/cuda/bin:${PATH}"', ': # Keep the mock command first in PATH')
                script = temp / "selection.sh"
                script.write_text(prefix + '\necho GATE_PASSED\n')
                command = ["bash", str(script)]
            cases = [(cc, "", f"0, Fixture GPU, 24576, {cc}", cc in SUPPORTED) for cc in (*SUPPORTED, *UNSUPPORTED)]
            mixed = "0, Fixture GPU, 16384, 12.0\n1, Fixture GPU, 24576, 8.6"
            cases += [("mixed", mask, mixed, False) for mask in ("", "0", "1", "GPU-fixture-unsupported")]
            for cc, mask, inventory, accepted in cases:
                env = dict(os.environ, PATH=str(temp) + os.pathsep + os.environ["PATH"],
                           CUDA_VISIBLE_DEVICES=mask, Q4SM_TEST_GPU=inventory)
                with self.subTest(powershell=powershell, cc=cc, mask=mask):
                    result = subprocess.run(command, env=env, cwd=td, text=True, capture_output=True, timeout=15)
                    if accepted:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn("GATE_PASSED", result.stdout)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("not supported by this fork's installer", result.stderr)
                        self.assertIn("Existing installation is unchanged", result.stderr)

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_shell_installer_selection(self):
        self.run_installer_prefix()

    @unittest.skipUnless(shutil.which("pwsh"), "PowerShell is required")
    def test_powershell_installer_selection(self):
        self.run_installer_prefix(powershell=True)


class ExistingCheckoutTests(unittest.TestCase):
    FORK = "https://github.com/santarinto/qwen4-fast-sm75.git"
    UPSTREAM = "https://github.com/chenwainuo/qwen4_fast.git"

    def run_checkout(self, remote, tracking="origin", detached=False, pull_status=0, requested_repo=None):
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            checkout = temp / "checkout"
            env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
            real_git = shutil.which("git")
            subprocess.run([real_git, "init", "-q", "-b", "main", str(checkout)], env=env, check=True)
            def git(*args):
                subprocess.run([real_git, "-C", str(checkout), *args], env=env, check=True)
            git("remote", "add", "origin", remote)
            if tracking:
                if tracking != "origin":
                    git("remote", "add", tracking, self.UPSTREAM)
                git("config", "branch.main.remote", tracking)
                git("config", "branch.main.merge", "refs/heads/main")
            if detached:
                (checkout / ".git/HEAD").write_text("0" * 40 + "\n")
            engine = checkout / "qwen4_fast_iq"
            engine.write_bytes(b"existing engine")
            deploy_marker = temp / "deploy-called"
            (checkout / "deploy.sh").write_text('#!/bin/bash\nprintf deployed > "$Q4SM_DEPLOY_MARKER"\n')
            config = (checkout / ".git/config").read_bytes()
            commands = temp / "commands"
            commands.mkdir()
            (commands / "git").write_text(
                '#!/bin/sh\nfor arg do\n'
                '  if [ "$arg" = pull ] || [ "$arg" = clone ]; then\n'
                '    printf called > "$Q4SM_PULL_MARKER"\n'
                '    exit "$Q4SM_PULL_STATUS"\n'
                '  fi\ndone\nexec "$Q4SM_REAL_GIT" "$@"\n')
            (commands / "git").chmod(0o755)
            source = (ROOT / "install.sh").read_text()
            # Keep the actual checkout/update logic; bypass only terminal reattachment.
            prefix = source[:source.index("  # Reattach controlling terminal")]
            script = temp / "install-selection.sh"
            script.write_text(prefix + '  exec bash deploy.sh "$@"\n}\nmain "$@"\n')
            pull_marker = temp / "pull-called"
            env.update(PATH=str(commands) + os.pathsep + os.environ["PATH"],
                       QWEN4_DIR=str(checkout), QWEN4_REPO_URL=requested_repo or self.FORK,
                       Q4SM_REAL_GIT=real_git, Q4SM_PULL_MARKER=str(pull_marker),
                       Q4SM_PULL_STATUS=str(pull_status), Q4SM_DEPLOY_MARKER=str(deploy_marker))
            result = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True, timeout=15)
            self.assertEqual((checkout / ".git/config").read_bytes(), config)
            self.assertEqual(engine.read_bytes(), b"existing engine")
            return result, pull_marker.exists(), deploy_marker.exists()

    def test_upstream_origin_and_tracking_mismatch_are_refused(self):
        for remote, tracking in ((self.UPSTREAM, "origin"), (self.FORK, "upstream")):
            with self.subTest(remote=remote, tracking=tracking):
                result, pulled, deployed = self.run_checkout(remote, tracking=tracking)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("does not track the requested repository", result.stderr)
                self.assertFalse(pulled)
                self.assertFalse(deployed)

    def test_equivalent_fork_https_and_ssh_urls_are_accepted(self):
        for remote in (self.FORK, "git@github.com:santarinto/qwen4-fast-sm75.git",
                       "ssh://git@github.com/Santarinto/qwen4-fast-sm75.git/"):
            with self.subTest(remote=remote):
                result, pulled, deployed = self.run_checkout(remote)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(pulled)
                self.assertTrue(deployed)

    def test_other_repository_urls_are_compared_exactly(self):
        remote = "https://example.invalid/project"
        result, pulled, deployed = self.run_checkout(remote, requested_repo=remote + "/")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(pulled)
        self.assertFalse(deployed)
        result, pulled, deployed = self.run_checkout(remote, requested_repo=remote)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(pulled)
        self.assertTrue(deployed)

    def test_unknown_tracking_and_detached_head_are_refused(self):
        for tracking, detached in ((None, False), ("origin", True)):
            with self.subTest(tracking=tracking, detached=detached):
                result, pulled, deployed = self.run_checkout(self.FORK, tracking=tracking, detached=detached)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("No deployment was started", result.stderr)
                self.assertFalse(pulled)
                self.assertFalse(deployed)

    def test_failed_verified_pull_does_not_run_deploy(self):
        result, pulled, deployed = self.run_checkout(self.FORK, pull_status=1)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Could not update the verified checkout", result.stderr)
        self.assertTrue(pulled)
        self.assertFalse(deployed)


if __name__ == "__main__":
    unittest.main()
