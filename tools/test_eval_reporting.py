"""CPU-only tests for evaluation reports; engine and GPU output is synthetic."""
import argparse
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import eval_accuracy as accuracy
import eval_kld as kld
import eval_provenance as provenance


class AccuracyTests(unittest.TestCase):
    def test_equal_total_exposes_changed_answers(self):
        receipt = json.loads(accuracy.S1_BASELINE.read_text())
        run = receipt["phases"]["gsm8k200"]
        self.assertEqual((run["correct"], run["total"]), (195, 200))
        good = next(r for r in run["details"] if r["correct"])
        bad = next(r for r in run["details"] if not r["correct"])
        good.update(correct=False, pred="99999")
        bad.update(correct=True, pred=bad["gold"])
        baseline = json.loads(accuracy.S1_BASELINE.read_text())
        report = accuracy.compare_s1_gsm8k(run, baseline)
        self.assertEqual(report["status"], "meets_baseline")
        self.assertEqual(report["newly_incorrect"], [good["idx"]])
        self.assertEqual(report["newly_correct"], [bad["idx"]])
        run["correct"] -= 1
        self.assertEqual(accuracy.compare_s1_gsm8k(run, baseline)["status"], "regression")
        good["n_tokens"] = 0
        self.assertEqual(accuracy.compare_s1_gsm8k(run, baseline)["status"], "inconclusive")

    def test_unreadable_baseline_input_is_inconclusive(self):
        receipt = json.loads(accuracy.S1_BASELINE.read_text())
        base = receipt["phases"]["gsm8k200"]
        flags = ["--model", "pack", "--ple-gguf", "ple", "--max-seq", "4096",
                 "--kv", "bf16", "--temp", "0", "--seed", "42"]
        with patch.object(accuracy.Path, "is_file", side_effect=PermissionError):
            mismatches = accuracy.s1_input_mismatches(
                receipt, flags, "nospec", 512, base["stop_ids"],
                base["dataset_provenance"]["raw_test_sha256"], "tokenizer")
        self.assertEqual(len(mismatches), 4)
        self.assertEqual(accuracy.compare_s1_gsm8k(base, receipt, mismatches)["status"], "inconclusive")

    def test_engine_batch_reports_actual_gpu(self):
        data = ("GPU: Quadro RTX 6000 (sm_75, 72 SMs, 24 GiB VRAM)\n"
                "=== PROMPT_IDX 0 ===\n[NOSPEC] 2 tokens 10.0 tok/s\nALL_NOSPEC_IDS: 12,34\n")
        record = {}
        with patch.object(accuracy.subprocess, "run", return_value=argparse.Namespace(returncode=0, stdout=data)):
            outputs, stats, _ = accuracy.run_engine_batch([[1]], "nospec", 2, [], [], provenance=record)
        self.assertEqual(outputs, {0: {"nospec": [12, 34]}})
        self.assertEqual(stats[0]["nospec"]["tokens"], 2)
        self.assertEqual(record["engine_gpu"], {"name": "Quadro RTX 6000", "compute_cap": "7.5"})


class ProvenanceTests(unittest.TestCase):
    def test_cpu_only_and_binary_hash(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(provenance, "_probe", return_value=None):
            binary = Path(tmp) / "engine"
            binary.write_bytes(b"abc")
            result = provenance.collect_provenance(binary)
        self.assertIsNone(result["git_commit"])
        self.assertIsNone(result["local_nvcc_release"])
        self.assertEqual(result["visible_gpu_inventory"], [])
        self.assertEqual(result["binary_sha256"],
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_visibility_and_toolkit(self):
        output = ("", "Cuda compilation tools, release 12.8, V12.8.93",
                  "0, GPU-aaaa, Quadro RTX 6000, 7.5, 620\n1, GPU-bbbb, RTX 3090, 8.6, 620", "abcdef")
        with patch.object(provenance, "_probe", side_effect=output), patch.dict(
            os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-bbbb"}
        ):
            result = provenance.collect_provenance()
        self.assertEqual(result["local_nvcc_version"], "12.8.93")
        self.assertEqual(result["visible_gpu_inventory"],
                         [{"name": "RTX 3090", "compute_cap": "8.6", "driver_version": "620"}])


class KldTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(kld, "collect_provenance", return_value={"git_commit": "synthetic"}))
        self.meta = self.root / "corpus.meta.json"
        self.meta.write_text(json.dumps({"total_tokens": 4, "sequences": [
            {"track": "assistant_chat", "ids": [0, 1], "eval_positions": [0]},
            {"track": "wikitext2_raw", "ids": [1, 0]},
        ]}))
        self.ref = self.dump("ref", [[0, 2], [0, 0], [2, 0], [0, 0]])
        self.turing = self.dump("turing", [[2, 0], [0, 0], [2, 0], [0, 0]])
        self.args = argparse.Namespace(meta=self.meta, ref=self.ref, cand=[f"turing={self.turing}"],
                                       out=self.root / "report.json")

    def dump(self, label, logits):
        arr = np.array(logits, dtype="<f2")
        path = self.root / f"{label}.q4lg"
        path.write_bytes(struct.pack("<4s3I", b"Q4LG", *arr.shape, 16) + arr.tobytes())
        return path

    def test_without_ampere(self):
        ids = self.root / "corpus.ids"
        ids.write_text("0,1\n1,0\n")
        kld.cmd_record_dump(argparse.Namespace(dump=self.turing, meta=self.meta, ids=ids,
                                              bin=self.root / "engine", engine_log=None, model=None, ple=None))
        report = kld.cmd_compare(self.args)
        self.assertEqual(json.loads(self.args.out.read_text()), report)
        self.assertEqual(report["ampere_comparison"]["status"], "pending")
        self.assertEqual(report["provenance"]["candidates"]["turing"]["status"], "recorded")
        self.assertEqual(report["provenance"]["reference"]["status"], "missing")
        self.assertAlmostEqual(report["combined"]["quants"][0]["mean_kld"], 0.76159, places=5)
        self.assertEqual(report["tracks"]["wikitext2_raw"]["quants"][0]["mean_kld"], 0)

    def test_ampere_input_compatibility(self):
        ampere = self.dump("ampere", [[2, 0], [0, 0], [2, 0], [0, 0]])
        self.args.cand.append(f"ampere={ampere}")
        hashes = {"model_sha256": "a" * 64, "ple_sha256": "b" * 64}
        kld._write_dump_provenance(self.turing, self.meta, hashes)
        kld._write_dump_provenance(ampere, self.meta, hashes)

        comparison = kld.cmd_compare(self.args)["ampere_comparison"]
        self.assertEqual(comparison["status"], "compared")
        self.assertEqual(comparison["tracks"]["combined_masked"]["quants"][0]["mean_kld"], 0)

        for label, dump in (("ampere", ampere), ("turing", self.turing)):
            for key in hashes:
                with self.subTest(candidate=label, missing=key):
                    incomplete = {**hashes, key: None} if label == "ampere" else {
                        name: value for name, value in hashes.items() if name != key
                    }
                    kld._write_dump_provenance(dump, self.meta, incomplete)
                    comparison = kld.cmd_compare(self.args)["ampere_comparison"]
                    self.assertEqual(comparison["status"], "inconclusive")
                    self.assertEqual(comparison["missing_hashes"], [f"{label}.{key}"])
                    self.assertIn("combined_masked", comparison["tracks"])
                    kld._write_dump_provenance(dump, self.meta, hashes)

        kld._write_dump_provenance(ampere, self.meta, {**hashes, "model_sha256": "c" * 64})
        with self.assertRaisesRegex(ValueError, "different inputs: model_sha256"):
            kld.cmd_compare(self.args)

    def test_rejects_corrupt_or_foreign_dumps(self):
        self.turing.write_bytes(self.turing.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "file size"):
            kld.cmd_compare(self.args)
        # Even a nonfinite value outside the evaluation mask is invalid.
        self.dump("turing", [[0, 2], [float("nan"), 0], [2, 0], [0, 0]])
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            kld.cmd_compare(self.args)
        self.dump("turing", [[0, 2], [0, 0], [2, 0], [0, 0]])
        kld._write_dump_provenance(self.turing, self.meta, {})
        self.meta.write_text(self.meta.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "dump or corpus"):
            kld.cmd_compare(self.args)


if __name__ == "__main__":
    unittest.main()
