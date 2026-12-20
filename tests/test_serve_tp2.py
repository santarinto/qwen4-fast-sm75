import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import serve  # noqa: E402


class TestDetectNvidiaGpus(unittest.TestCase):
    def _mock_output(self, text: str):
        return mock.patch.object(subprocess, "check_output", return_value=text)

    def test_parses_and_respects_cvd_without_mutating_env(self):
        smi = (
            "0, Quadro RTX 6000, 24576, 7.5\n"
            "1, Quadro RTX 6000, 24576, 7.5\n"
            "2, NVIDIA RTX 5090, 32768, 12.0\n"
        )
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1,0"}, clear=False):
            with self._mock_output(smi):
                gpus = serve.detect_nvidia_gpus()
            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "1,0")
        self.assertEqual(
            gpus,
            [
                ("1", "Quadro RTX 6000", 24576, 7, 5),
                ("0", "Quadro RTX 6000", 24576, 7, 5),
            ],
        )

    def test_unset_cvd_returns_all_without_mutation(self):
        smi = (
            "0, Quadro RTX 6000, 24576, 7.5\n"
            "1, NVIDIA RTX 5090, 32768, 12.0\n"
        )
        env = dict(os.environ)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        with mock.patch.dict(os.environ, env, clear=True):
            with self._mock_output(smi):
                gpus = serve.detect_nvidia_gpus()
            self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)
        self.assertEqual(len(gpus), 2)
        self.assertEqual((gpus[0][3], gpus[0][4]), (7, 5))
        self.assertEqual((gpus[1][3], gpus[1][4]), (12, 0))

    def test_cvd_minus_one_and_empty_and_stop_at_invalid(self):
        smi = (
            "0, Quadro RTX 6000, 24576, 7.5, GPU-aaaa-1111\n"
            "1, Quadro RTX 6000, 24576, 7.5, GPU-bbbb-2222\n"
        )
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}, clear=False):
            with self._mock_output(smi):
                self.assertEqual(serve.detect_nvidia_gpus(), [])
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
            with self._mock_output(smi):
                self.assertEqual(serve.detect_nvidia_gpus(), [])
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,-1,1"}, clear=False):
            with self._mock_output(smi):
                self.assertEqual(
                    serve.detect_nvidia_gpus(),
                    [("0", "Quadro RTX 6000", 24576, 7, 5)],
                )

    def test_cvd_uuid_full_and_prefix_selectors(self):
        smi = (
            "0, Quadro RTX 6000, 24576, 7.5, GPU-11111111-aaaa-bbbb-cccc-000000000001\n"
            "1, Quadro RTX 6000, 24576, 7.5, GPU-22222222-aaaa-bbbb-cccc-000000000002\n"
            "2, NVIDIA RTX 5090, 32768, 12.0, GPU-33333333-aaaa-bbbb-cccc-000000000003\n"
        )
        with mock.patch.dict(
            os.environ,
            {"CUDA_VISIBLE_DEVICES": "GPU-22222222,GPU-11111111-aaaa-bbbb-cccc-000000000001"},
            clear=False,
        ):
            with self._mock_output(smi):
                gpus = serve.detect_nvidia_gpus()
        self.assertEqual(
            gpus,
            [
                ("1", "Quadro RTX 6000", 24576, 7, 5),
                ("0", "Quadro RTX 6000", 24576, 7, 5),
            ],
        )

        # Ambiguous UUID prefix must not select arbitrary GPUs.
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-"}, clear=False):
            with self._mock_output(smi):
                self.assertEqual(serve.detect_nvidia_gpus(), [])


class TestServeTp2CommandBuilder(unittest.TestCase):
    TWO_SM75 = [
        ("0", "Quadro RTX 6000", 24576, 7, 5),
        ("1", "Quadro RTX 6000", 24576, 7, 5),
    ]
    ONE_SM75 = [("0", "Quadro RTX 6000", 24576, 7, 5)]
    TWO_SM80 = [
        ("0", "NVIDIA A100", 40960, 8, 0),
        ("1", "NVIDIA A100", 40960, 8, 0),
    ]

    def _make_fake_repo(self, root: Path, tp2_capable: bool = True) -> tuple[Path, Path]:
        repo = root / "repo"
        repo.mkdir()
        marker = "# TP2_ACTIVE unsupported_mode_tp2\n" if tp2_capable else ""
        (repo / "qwen4_fast_iq").write_text("#!/bin/sh\n" + marker, encoding="utf-8")
        models = root / "models"
        (models / "iq3_xxs").mkdir(parents=True)
        (models / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf").write_bytes(b"ple")
        (models / "iq3_xxs" / "dflash2_q4.q4iq").write_bytes(b"df")
        return repo, models

    def test_auto_tp2_prefers_q6_then_q8_then_ud_iq4_xs_then_iq3_xxs(self):
        with tempfile.TemporaryDirectory() as td:
            repo, models = self._make_fake_repo(Path(td))
            (models / "iq3_xxs" / "qwen4_iq.q4iq").write_bytes(b"iq3")
            (models / "ud_iq4_xs").mkdir()
            (models / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq").write_bytes(b"iq4")
            (models / "q8_0").mkdir()
            (models / "q8_0" / "qwen4_q8_0.q4iq").write_bytes(b"q8")
            (models / "q6_k").mkdir()
            (models / "q6_k" / "qwen4_q6.q4iq").write_bytes(b"q6")

            env = dict(os.environ)
            env.pop("CUDA_VISIBLE_DEVICES", None)
            with mock.patch.dict(os.environ, env, clear=True), \
                 mock.patch.object(sys, "platform", "linux"), \
                 mock.patch.object(serve, "detect_nvidia_gpus", return_value=self.TWO_SM75):
                cmd, desc = serve.build_default_engine_cmd(
                    repo_root=repo,
                    models_dir=models,
                    track="auto",
                    prec_flag="--fp6",
                    max_seq=None,
                    kv_mode=None,
                    expert_profile=None,
                    decode_mode="hybrid",
                )
                self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)
            self.assertIn("--tp2", cmd)
            self.assertIn("--serve-stdin", cmd)
            self.assertEqual(cmd[cmd.index("--mode") + 1], "dflash2")
            self.assertEqual(cmd[cmd.index("--kv") + 1], "int8")
            self.assertEqual(cmd[cmd.index("--max-seq") + 1], "65536")
            self.assertEqual(Path(cmd[cmd.index("--model") + 1]), models / "q6_k" / "qwen4_q6.q4iq")
            self.assertIn("--dflash", cmd)
            self.assertNotIn("--expert-profile", cmd)
            self.assertIn("ud_q6_k tp2", desc)

            # Remove Q6 -> selects Q8_0
            (models / "q6_k" / "qwen4_q6.q4iq").unlink()
            with mock.patch.object(sys, "platform", "linux"), \
                 mock.patch.object(serve, "detect_nvidia_gpus", return_value=self.TWO_SM75):
                cmd, desc = serve.build_default_engine_cmd(
                    repo, models, "auto", "--fp6", None, None, "/tmp/prof.bin", decode_mode="nospec"
                )
            self.assertEqual(Path(cmd[cmd.index("--model") + 1]), models / "q8_0" / "qwen4_q8_0.q4iq")
            self.assertEqual(cmd[cmd.index("--mode") + 1], "nospec")
            self.assertEqual(cmd[cmd.index("--expert-profile") + 1], "/tmp/prof.bin")
            self.assertNotIn("--dflash", cmd)
            self.assertIn("q8_0 tp2", desc)

            # Root fallback filename for ud_q6_k
            (models / "qwen4_q6.q4iq").write_bytes(b"q6-root")
            self.assertEqual(serve._resolve_track_model(models, "ud_q6_k"), models / "qwen4_q6.q4iq")
            # ud_q6_k subdirectory takes priority over q6_k/root
            (models / "ud_q6_k").mkdir()
            (models / "ud_q6_k" / "qwen4_q6.q4iq").write_bytes(b"q6-sub")
            self.assertEqual(serve._resolve_track_model(models, "ud_q6_k"), models / "ud_q6_k" / "qwen4_q6.q4iq")

    def test_explicit_single_gpu_track_on_two_sm75_and_auto_non_tp2_constraints(self):
        with tempfile.TemporaryDirectory() as td:
            repo, models = self._make_fake_repo(Path(td))
            (models / "ud_iq4_xs").mkdir()
            (models / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq").write_bytes(b"iq4")

            with mock.patch.object(sys, "platform", "linux"), \
                 mock.patch.object(serve, "detect_nvidia_gpus", return_value=self.TWO_SM75):
                cmd, _ = serve.build_default_engine_cmd(
                    repo, models, "ud_iq4_xs", "--fp6", None, None, None, tp2=False
                )
                self.assertNotIn("--tp2", cmd)

                cmd_tp2, _ = serve.build_default_engine_cmd(
                    repo, models, "ud_iq4_xs", "--fp6", None, None, None, tp2=True
                )
                self.assertIn("--tp2", cmd_tp2)

                # Explicit bf16 with track=auto falls back to single GPU instead of failing.
                cmd_bf16, _ = serve.build_default_engine_cmd(
                    repo, models, "auto", "--fp6", None, "bf16", None, tp2=False
                )
                self.assertNotIn("--tp2", cmd_bf16)
                self.assertEqual(cmd_bf16[cmd_bf16.index("--kv") + 1], "bf16")

                # Explicit --tp2 rejects invalid kv / max_seq.
                with self.assertRaises(ValueError):
                    serve.build_default_engine_cmd(
                        repo, models, "auto", "--fp6", 32768, None, None, tp2=True
                    )
                with self.assertRaises(ValueError):
                    serve.build_default_engine_cmd(
                        repo, models, "auto", "--fp6", None, "bf16", None, tp2=True
                    )

    def test_rejects_tp2_on_wrong_topology_and_q6_q8_on_single_gpu(self):
        with tempfile.TemporaryDirectory() as td:
            repo, models = self._make_fake_repo(Path(td))
            (models / "ud_q6_k").mkdir()
            (models / "ud_q6_k" / "qwen4_q6.q4iq").write_bytes(b"q6")
            (models / "q8_0").mkdir()
            (models / "q8_0" / "qwen4_q8_0.q4iq").write_bytes(b"q8")

            with mock.patch.object(sys, "platform", "linux"):
                with mock.patch.object(serve, "detect_nvidia_gpus", return_value=self.ONE_SM75), \
                     mock.patch.object(serve, "detect_nvidia_gpu", return_value=("Quadro RTX 6000", 24576, 7)):
                    with self.assertRaises(ValueError):
                        serve.build_default_engine_cmd(repo, models, "auto", "--fp6", None, None, None, tp2=True)
                    with self.assertRaises(ValueError):
                        serve.build_default_engine_cmd(repo, models, "ud_q6_k", "--fp6", None, None, None)
                    with self.assertRaises(ValueError):
                        serve.build_default_engine_cmd(repo, models, "q8_0", "--fp6", None, None, None)

                with mock.patch.object(serve, "detect_nvidia_gpus", return_value=self.TWO_SM80):
                    with self.assertRaises(ValueError):
                        serve.build_default_engine_cmd(repo, models, "auto", "--fp6", None, None, None, tp2=True)

    def test_shared_asset_resolution_for_q6_and_q8(self):
        with tempfile.TemporaryDirectory() as td:
            models = Path(td) / "models"
            (models / "q6_k").mkdir(parents=True)
            ple = models / "q6_k" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
            ple.write_bytes(b"ple")
            df = models / "dflash2_q4.q4iq"
            df.write_bytes(b"df")
            self.assertEqual(
                serve._resolve_shared_iq_asset(models, "ud_q6_k", "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
                ple,
            )
            self.assertEqual(
                serve._resolve_shared_iq_asset(models, "q8_0", "dflash2_q4.q4iq"),
                df,
            )
            # Q8 must also find shared assets stored under ud_q6_k/ or q6_k/.
            df.unlink()
            q6_df = models / "q6_k" / "dflash2_q4.q4iq"
            q6_df.write_bytes(b"q6-df")
            self.assertEqual(
                serve._resolve_shared_iq_asset(models, "q8_0", "dflash2_q4.q4iq"),
                q6_df,
            )
            (models / "ud_q6_k").mkdir()
            udq6_ple = models / "ud_q6_k" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
            udq6_ple.write_bytes(b"udq6-ple")
            ple.unlink()
            self.assertEqual(
                serve._resolve_shared_iq_asset(models, "q8_0", "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
                udq6_ple,
            )

    def test_resolve_worker_mode_matches_engine_tp2_default(self):
        self.assertEqual(serve._resolve_worker_mode(["./qwen4_fast_iq", "--tp2", "--serve-stdin"], "hybrid"), "nospec")
        self.assertEqual(serve._resolve_worker_mode(["./qwen4_fast_iq", "--tp2", "--mode", "dflash2"], "hybrid"), "dflash2")
        self.assertEqual(serve._resolve_worker_mode(["./qwen4_fast_iq", "--tp2", "--mode", "nospec"], "hybrid"), "nospec")
        self.assertEqual(serve._resolve_worker_mode(["./qwen4_fast_iq", "--tp2", "--mode", "hybrid"], "hybrid"), "dflash2")
        self.assertEqual(serve._resolve_worker_mode(["./qwen4_fast_iq", "--serve-stdin"], "hybrid"), "hybrid")

    def test_prefix_cache_default_off_and_explicit_four_slots(self):
        # Default: prefix cache is opt-in only; no flag is added and effective slots = 0.
        cmd = ["./qwen4_fast_iq", "--tp2", "--mode", "dflash2"]
        self.assertEqual(serve.resolve_prefix_cache_slots(cmd, 0), 0)
        self.assertNotIn("--prefix-cache-slots", cmd)
        self.assertNotIn("--no-prefix-cache", cmd)

        # Explicit opt-in: --prefix-cache-slots 4 is forwarded to the engine.
        cmd4 = ["./qwen4_fast_iq", "--tp2", "--mode", "dflash2"]
        self.assertEqual(serve.resolve_prefix_cache_slots(cmd4, 4), 4)
        self.assertEqual(cmd4[-2:], ["--prefix-cache-slots", "4"])

        # Existing engine-command flags take precedence.
        cmd_engine = ["./qwen4_fast_iq", "--prefix-cache-slots", "2"]
        self.assertEqual(serve.resolve_prefix_cache_slots(cmd_engine, 4), 2)
        self.assertEqual(cmd_engine.count("--prefix-cache-slots"), 1)
        cmd_disabled = ["./qwen4_fast_iq", "--no-prefix-cache"]
        self.assertEqual(serve.resolve_prefix_cache_slots(cmd_disabled, 4), 0)
        self.assertNotIn("--prefix-cache-slots", cmd_disabled)

    def test_serve_main_prefix_cache_default_off_and_explicit_four_including_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            repo, models = self._make_fake_repo(Path(td))
            (repo / "tools").mkdir()
            (repo / "tools" / "serve.py").write_text("", encoding="utf-8")
            (models / "q6_k").mkdir()
            (models / "q6_k" / "qwen4_q6.q4iq").write_bytes(b"q6")
            (models / "ud_iq4_xs").mkdir()
            (models / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq").write_bytes(b"iq4")

            def run_main(argv, side_effect):
                launched = []
                fake_w = mock.MagicMock()
                fake_w.cancel_supported = True

                def fake_worker(cmd, **_kw):
                    launched.append(list(cmd))
                    res = side_effect[len(launched) - 1]
                    if isinstance(res, Exception):
                        raise res
                    return fake_w if res is None else res

                def fake_init(self, addr, _handler):
                    self.server_address = addr
                    self.daemon_threads = True

                with mock.patch.object(serve, "__file__", str(repo / "tools" / "serve.py")), \
                     mock.patch.object(sys, "platform", "linux"), \
                     mock.patch.object(sys, "argv", ["serve.py", "--models-dir", str(models), "--tokenizer", str(models), *argv]), \
                     mock.patch.object(serve, "detect_nvidia_gpus", return_value=self.TWO_SM75), \
                     mock.patch.object(serve.ThreadingHTTPServer, "__init__", fake_init), \
                     mock.patch.object(serve.ThreadingHTTPServer, "serve_forever", return_value=None), \
                     mock.patch.object(serve.ThreadingHTTPServer, "server_close", return_value=None), \
                     mock.patch.object(serve, "load_qwen4_tokenizer", return_value=mock.MagicMock()), \
                     mock.patch.object(serve, "EngineWorker", side_effect=fake_worker):
                    serve.main()
                return launched

            # Default: both the primary auto-TP2 command and the single-GPU fallback
            # stay without prefix-cache flags.
            launched = run_main([], [RuntimeError("no p2p"), None])
            self.assertEqual(len(launched), 2)
            self.assertIn("--tp2", launched[0])
            self.assertNotIn("--tp2", launched[1])
            for cmd in launched:
                self.assertNotIn("--prefix-cache-slots", cmd)

            # Explicit opt-in: 4 slots are forwarded on both primary and fallback.
            launched = run_main(["--prefix-cache-slots", "4"], [RuntimeError("no p2p"), None])
            self.assertEqual(len(launched), 2)
            for cmd in launched:
                self.assertIn("--prefix-cache-slots", cmd)
                self.assertEqual(cmd[cmd.index("--prefix-cache-slots") + 1], "4")

    def test_engine_worker_sends_dflash2_and_honors_caps_cancel(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "fake_tp2.py"
            log = Path(td) / "req.log"
            script.write_text(
                "import sys\n"
                f"with open({str(log)!r}, 'a', encoding='utf-8') as log:\n"
                "    print('TP2_ACTIVE ranks=2 dflash2 p2p=1 kv=int8 max_seq=65536', flush=True)\n"
                "    print('CAPS cancel_sigusr1', flush=True)\n"
                "    print('READY', flush=True)\n"
                "    for ln in sys.stdin:\n"
                "        ln = ln.strip()\n"
                "        log.write(ln + '\\n'); log.flush()\n"
                "        if ln == 'QUIT': break\n"
                "        print('T 42', flush=True)\n"
                "        print('DONE 1 100.0 50.0 2.500', flush=True)\n",
                encoding="utf-8",
            )
            w = serve.EngineWorker(
                [sys.executable, str(script), "--tp2", "--mode", "dflash2"],
                default_mode="dflash2",
                sampling_enabled=True,
            )
            try:
                self.assertEqual(w.cancel_supported, hasattr(signal, "SIGUSR1"))
                toks = []
                stats = {}
                for kind, payload in w.stream_tokens(
                    [1, 2, 3],
                    max_new=4,
                    stop_ids=[248046],
                    mode="hybrid",
                    temperature=0.7,
                    top_p=0.95,
                    top_k=20,
                    seed=123,
                ):
                    if kind == "tokens":
                        toks.extend(payload)
                    elif kind == "done":
                        stats = payload
                self.assertEqual(toks, [42])
                self.assertEqual(stats["avg_accept"], 2.5)
            finally:
                w.stop()
            lines = log.read_text(encoding="utf-8").strip().splitlines()
            self.assertTrue(lines[0].startswith("GEN_S dflash2 4 0.7"))
            self.assertEqual(lines[-1], "QUIT")

    def test_auto_tp2_skipped_on_windows_and_old_binary(self):
        with tempfile.TemporaryDirectory() as td:
            repo, models = self._make_fake_repo(Path(td), tp2_capable=False)
            (models / "ud_iq4_xs").mkdir()
            (models / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq").write_bytes(b"iq4")

            # Old binary lacking TP2 serve markers must stay single-GPU on Linux.
            with mock.patch.object(sys, "platform", "linux"), \
                 mock.patch.object(serve, "detect_nvidia_gpus", return_value=self.TWO_SM75):
                cmd, _ = serve.build_default_engine_cmd(
                    repo, models, "auto", "--fp6", None, None, None
                )
                self.assertNotIn("--tp2", cmd)

            # Even with TP2-capable binary, Windows must not auto-select TP2.
            (repo / "qwen4_fast_iq").write_text("#!/bin/sh\n# TP2_ACTIVE unsupported_mode_tp2\n", encoding="utf-8")
            with mock.patch.object(sys, "platform", "win32"), \
                 mock.patch.object(serve, "detect_nvidia_gpus", return_value=self.TWO_SM75):
                cmd, _ = serve.build_default_engine_cmd(
                    repo, models, "auto", "--fp6", None, None, None
                )
                self.assertNotIn("--tp2", cmd)

    def test_tp2_fatal_err_retires_child_as_runtime_error(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "fake_fatal.py"
            script.write_text(
                "import sys\n"
                "print('READY', flush=True)\n"
                "for ln in sys.stdin:\n"
                "    print('ERR tp2_fatal verify timeout', flush=True)\n"
                "    sys.exit(1)\n",
                encoding="utf-8",
            )
            w = serve.EngineWorker([sys.executable, str(script), "--tp2", "--mode", "dflash2"], default_mode="dflash2")
            try:
                with self.assertRaises(RuntimeError):
                    list(w.stream_tokens([1, 2, 3], max_new=4, stop_ids=[248046]))
                self.assertIsNone(w.proc)
            finally:
                w.stop()

    def test_auto_tp2_q6_falls_back_to_single_gpu_when_available(self):
        with tempfile.TemporaryDirectory() as td:
            repo, models = self._make_fake_repo(Path(td))
            (repo / "tools").mkdir()
            (repo / "tools" / "serve.py").write_text("", encoding="utf-8")
            (models / "q6_k").mkdir()
            (models / "q6_k" / "qwen4_q6.q4iq").write_bytes(b"q6")
            (models / "ud_iq4_xs").mkdir()
            (models / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq").write_bytes(b"iq4")

            def run_main(argv, side_effect):
                launched = []
                fake_w = mock.MagicMock()
                fake_w.cancel_supported = True

                def fake_worker(cmd, **_kw):
                    launched.append(list(cmd))
                    res = side_effect[len(launched) - 1]
                    if isinstance(res, Exception):
                        raise res
                    return fake_w if res is None else res

                def fake_init(self, addr, _handler):
                    self.server_address = addr
                    self.daemon_threads = True

                with mock.patch.object(serve, "__file__", str(repo / "tools" / "serve.py")), \
                     mock.patch.object(sys, "platform", "linux"), \
                     mock.patch.object(sys, "argv", ["serve.py", "--models-dir", str(models), "--tokenizer", str(models), *argv]), \
                     mock.patch.object(serve, "detect_nvidia_gpus", return_value=self.TWO_SM75), \
                     mock.patch.object(serve.ThreadingHTTPServer, "__init__", fake_init), \
                     mock.patch.object(serve.ThreadingHTTPServer, "serve_forever", return_value=None), \
                     mock.patch.object(serve.ThreadingHTTPServer, "server_close", return_value=None), \
                     mock.patch.object(serve, "load_qwen4_tokenizer", return_value=mock.MagicMock()), \
                     mock.patch.object(serve, "EngineWorker", side_effect=fake_worker):
                    serve.main()
                return launched

            # 1) track=auto with Q6 + UD_IQ4_XS retries single-GPU UD_IQ4_XS.
            launched = run_main([], [RuntimeError("no p2p"), None])
            self.assertEqual(len(launched), 2)
            self.assertIn("--tp2", launched[0])
            self.assertEqual(Path(launched[0][launched[0].index("--model") + 1]), models / "q6_k" / "qwen4_q6.q4iq")
            self.assertNotIn("--tp2", launched[1])
            self.assertEqual(Path(launched[1][launched[1].index("--model") + 1]), models / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq")

            # 2) Explicit --track ud_q6_k stays fatal (no single-GPU retry).
            with self.assertRaisesRegex(RuntimeError, "no p2p"):
                run_main(["--track", "ud_q6_k"], [RuntimeError("no p2p")])

            # 3) Explicit --tp2 stays fatal (no single-GPU retry).
            with self.assertRaisesRegex(RuntimeError, "no p2p"):
                run_main(["--tp2"], [RuntimeError("no p2p")])

            # 4) track=auto with ONLY Q6 (no single-GPU pack) re-raises original TP2 error.
            (models / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq").unlink()
            with self.assertRaisesRegex(RuntimeError, "no p2p"):
                run_main([], [RuntimeError("no p2p")])


if __name__ == "__main__":
    unittest.main()
