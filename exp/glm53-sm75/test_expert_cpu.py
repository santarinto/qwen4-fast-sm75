"""Focused CPU test for routed_expert with IQ2_S down (Q4SM-89)."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
ORACLE = os.environ.get("GLM_IQ2S_ORACLE") or os.environ.get("GLM_MIX_ORACLE") or str(HERE / "q8_ops.so")


@unittest.skipUnless(Path(ORACLE).exists(), "set GLM_IQ2S_ORACLE to the pinned q8_ops.so")
class ExpertCpuTests(unittest.TestCase):
    def test_iq2_s_down_and_iq3_unchanged(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("Q4SM_TEST_TMP")) as tmp:
            binary = Path(tmp) / "expert_cpu_test"
            build = subprocess.run(
                ["c++", "-std=c++17", "-O2", f"-I{HERE.parents[1] / 'csrc'}",
                 str(HERE / "expert_cpu_test.cpp"), "-ldl", "-o", str(binary)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(binary), ORACLE], capture_output=True,
                                 text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stderr)
            for label in ("iq2_s_down", "iq2_s_routed", "iq3_xxs_routed"):
                self.assertIn(label, run.stdout)
            self.assertIn("PASS expert_cpu_test", run.stdout)


if __name__ == "__main__":
    unittest.main()
