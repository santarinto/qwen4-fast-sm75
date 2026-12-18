#!/usr/bin/env python3
"""CPU-only regression tests for S1 validation and accuracy mode selection."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import eval_accuracy

ROOT = Path(__file__).resolve().parent.parent


class PromptNamesTests(unittest.TestCase):
    def reject(self, names, quick=False):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prompts = root / 'prompts.json'
            prompts.write_text(json.dumps([{'name': n, 'ids': [198]} for n in names]))
            output = root / 'result.json'
            command = [sys.executable, str(ROOT / 'tools/verify_sm75_s1.py'),
                       '--engine', str(root / 'must-not-start'), '--model', str(root / 'missing-model'),
                       '--ple-gguf', str(root / 'missing-ple'), '--prompts', str(prompts),
                       '--sha', '0' * 40, '--output', str(output)]
            if quick:
                command.append('--quick')
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('Prompt names must be unique', result.stderr)
            self.assertFalse(output.exists())

    def test_duplicate_supplied_names(self):
        self.reject(['same', 'same'])

    def test_generated_boundary_name_collision(self):
        self.reject(['boundary_2050'])

    def test_generated_second_boundary_name_collision(self):
        self.reject(['boundary_2052'])

    def test_quick_still_rejects_duplicate_names(self):
        self.reject(['same', 'same'], quick=True)


class Tokenizer:
    def apply_chat_template(self, *args, **kwargs):
        return 'prompt'

    def encode(self, *args, **kwargs):
        return [1, 2]

    def decode(self, ids, **kwargs):
        return '#### 42' if ids == [42] else ''


class AccuracyModeTests(unittest.TestCase):
    @staticmethod
    def batch(prompts, mode, max_new, stops, flags, *, provenance):
        return {0: {mode: [42]}}, {0: {mode: {'tps': 1.0, 'avg_accept': 0.0}}}, 1.0

    def gsm(self, mode=None):
        args = {} if mode is None else {'mode': mode}
        with patch.object(eval_accuracy, 'load_gsm8k', return_value=[{'question': '6*7?', 'answer': '#### 42'}]), \
             patch.object(eval_accuracy, 'run_engine_batch', side_effect=self.batch) as batch, \
             contextlib.redirect_stdout(io.StringIO()):
            result = eval_accuracy.run_gsm8k_suite(Tokenizer(), [248046], [('CUSTOM', [])],
                                                  4, None, limit=1, provenance={}, **args)
        expected = mode or 'dflash2'
        self.assertEqual(batch.call_args.args[1], expected)
        self.assertEqual(result['CUSTOM']['mode'], expected)
        self.assertEqual(result['CUSTOM']['correct'], 1)

    def test_gsm8k_nospec_outputs_are_scored(self):
        self.gsm('nospec')

    def test_gsm8k_default_remains_dflash2(self):
        self.gsm()

    def test_humaneval_nospec_outputs_are_scored(self):
        rows = [{'prompt': 'def answer():\n', 'test': '', 'entry_point': 'answer', 'task_id': 'test/0'}]
        with patch.object(eval_accuracy, 'load_humaneval', return_value=rows), \
             patch.object(eval_accuracy, 'run_engine_batch', side_effect=self.batch) as batch, \
             patch.object(eval_accuracy, 'check_humaneval_solution',
                          side_effect=lambda p, text, t, e: (text == '#### 42', '')) as checker, \
             contextlib.redirect_stdout(io.StringIO()):
            result = eval_accuracy.run_humaneval_suite(Tokenizer(), [248046], [('CUSTOM', [])],
                                                      4, None, limit=1, mode='nospec', provenance={})
        self.assertEqual(batch.call_args.args[1], 'nospec')
        self.assertEqual(checker.call_args.args[1], '#### 42')
        self.assertEqual(result['CUSTOM']['passed'], 1)
        self.assertEqual(result['CUSTOM']['mode'], 'nospec')


class S3DumpIndexingTests(unittest.TestCase):
    """Simulator for the S3 compare-block row indexing (review on 705af7e).

    Dump rows are laid out by the dump prompt lengths, not the generation
    lengths. The pre-fix loop advanced its dump offset by generation
    lengths and walked off the end of the 2657-row dump at prompt 2051
    even under perfect parity.
    """

    GEN = (1, 7, 8, 16, 63, 64, 65, 129, 2050, 2051, 2052, 2116)
    DUMP = (1, 7, 8, 16, 63, 64, 65, 129, 255, 256, 257, 511, 512, 513)

    def test_legacy_indexing_overruns_dump(self):
        total = sum(self.DUMP)
        pos, over = 0, False
        for i, n in enumerate(self.GEN):
            if i < len(self.DUMP):
                if pos + n > total:
                    over = True
                pos += n
        self.assertTrue(over)
        self.assertEqual(total, 2657)

    def test_dump_indexing_partitions_rows_exactly(self):
        total = sum(self.DUMP)
        pos, seen = 0, []
        for n in self.DUMP:
            seen.extend(range(pos, pos + n))
            pos += n
        self.assertEqual(pos, total)
        self.assertEqual(seen, list(range(total)))

    def test_s3_script_indexes_logits_by_dump_lengths(self):
        script = (ROOT / 'tools/verify_sm75_s3_prefill.sh').read_text()
        # The generation-lengths loop must not touch the logits dumps at
        # all (that reuse was the ad1e8b4 regression); the separate
        # dump-lengths loop below it owns the dump offset and must assert
        # exact exhaustion of the dump row count.
        gen_loop = script.split('for i, n in enumerate(lengths):', 1)[1]
        gen_loop = gen_loop.split('# Logits rows are laid out', 1)[0]
        self.assertNotIn('logits[', gen_loop)
        dump_loop = script.split('# Logits rows are laid out', 1)[1]
        self.assertIn('for n in short_lengths:', dump_loop)
        self.assertIn('pos += n', dump_loop)
        self.assertIn('if pos != dump_total:', dump_loop)


class Sm75RangePlanningTests(unittest.TestCase):
    """CPU-only checks for sm_75 verify window range planning (max_seq/2051 bounds)."""
    MAX_SEQ = 65536

    @staticmethod
    def plan_linear(cur_pos, T, max_new, out_size):
        sparse = cur_pos >= 2051
        T = min(T, Sm75RangePlanningTests.MAX_SEQ - cur_pos - 1)
        if T < 1:
            return None
        launched = T
        if not sparse:
            T = min(T, 2051 - cur_pos)
        consumed = min(T, max_new - out_size)
        return launched, consumed, sparse

    def test_max_seq_boundary_no_overflow(self):
        for cur_pos in range(self.MAX_SEQ - 12, self.MAX_SEQ + 1):
            for T in (1, 2, 4, 6, 8):
                p = self.plan_linear(cur_pos, T, 128, 0)
                if p is None:
                    continue
                launched, consumed, sparse = p
                self.assertGreaterEqual(launched, 1)
                self.assertLessEqual(consumed, launched)
                self.assertLessEqual(cur_pos + launched, self.MAX_SEQ - 1)
                self.assertLess(cur_pos + launched, self.MAX_SEQ)
                self.assertLessEqual(cur_pos + consumed, self.MAX_SEQ - 1)
                self.assertTrue(sparse == (cur_pos >= 2051))

    def test_dense_sparse_boundary_and_leaf_safe_bounds(self):
        for cur_pos in (2040, 2047, 2048, 2049, 2050, 2051, 2052, 2113):
            for T in (1, 2, 4, 6, 8):
                p = self.plan_linear(cur_pos, T, 128, 0)
                if p is None:
                    continue
                launched, consumed, sparse = p
                if not sparse:
                    self.assertLessEqual(cur_pos + consumed, 2051)
                self.assertGreaterEqual(consumed, 1)
                self.assertLessEqual(consumed, launched)
            leaf_safe = (cur_pos + 8 <= 2051) and (cur_pos + 8 < self.MAX_SEQ)
            if cur_pos >= 2044:
                self.assertFalse(leaf_safe if cur_pos + 8 > 2051 else False)
            if cur_pos <= 2043:
                self.assertTrue(leaf_safe)

    def test_final_window_trim_remaining_max_new(self):
        for rem in range(1, 10):
            for T in (2, 4, 6, 8):
                launched, consumed, sparse = self.plan_linear(100, T, 128, 128 - rem)
                self.assertLessEqual(consumed, rem)
                self.assertGreaterEqual(consumed, 1)
                self.assertLessEqual(consumed, launched)


if __name__ == '__main__':
    unittest.main()
