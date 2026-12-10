"""CPU-only regression checks for refusing incompatible release binaries."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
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


if __name__ == "__main__":
    unittest.main()
