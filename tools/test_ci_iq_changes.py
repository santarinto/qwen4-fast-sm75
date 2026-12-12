#!/usr/bin/env python3
"""CPU-only tests for optional-build detection and its required-check gate."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from ci_iq_changes import affects_cuda_build, ampere_required, changed_paths, gate_passes

SCRIPT = Path(__file__).with_name('ci_iq_changes.py')
BASE, HEAD = 'a' * 40, 'b' * 40
PR = {'pull_request': {'base': {'sha': BASE}, 'head': {'sha': HEAD}}}


class ChangeTests(unittest.TestCase):
    def test_cuda_and_build_paths(self):
        for path in ['csrc/engine_iq.cu', 'csrc/cpu_moe_iq.hpp', 'csrc/metal/engine_metal.mm',
                     'tests/sm75_isa_probe.cu', 'include/kernel.cuh', 'CMakeLists.txt',
                     'native/CMakeLists.txt', 'cmake/config.in', 'native/options.cmake',
                     'Makefile.metal', 'install.sh', 'deploy.ps1', '.github/workflows/ci.yml',
                     '.github/workflows/compile-iq-sm75.yml',
                     '.github/actions/cuda/action.yml', 'tools/ci_compile_iq.sh',
                     'tools/ci_iq_changes.py', 'tools/test_ci_iq_changes.py',
                     'tools/bench_sm75_dp4a_vs_s8tc.sh', 'tools/check_ptxas_spills.py',
                     'tools/check_sm75_build.sh', 'windows/project.vcxproj']:
            with self.subTest(path=path):
                self.assertTrue(affects_cuda_build(path))

    def test_docs_benchmarks_web_and_config_skip_ampere(self):
        for path in ['README.md', 'AGENTS.md', 'docs/REPORT-sm75.md', '.coderabbit.yaml',
                     'benchmarks/sm75/result.json', 'web/src/App.tsx', 'web/package-lock.json',
                     'tools/serve.py']:
            with self.subTest(path=path):
                self.assertFalse(affects_cuda_build(path))

    def test_pull_request_uses_base_and_head(self):
        reader = Mock(return_value=['docs/change.md'])
        self.assertFalse(ampere_required('pull_request', PR, reader)[0])
        reader.assert_called_once_with(BASE, HEAD, merge_base=True)

    def test_push_to_main_always_builds_without_diff(self):
        # Pushes land on main: full builds run even for docs-only pushes,
        # without needing diff endpoints. Only PRs may skip via the diff.
        for event in [{'before': BASE, 'after': HEAD}, {'before': '0' * 40, 'after': HEAD}, {}]:
            with self.subTest(event=event):
                reader = Mock(return_value=['README.md'])
                self.assertTrue(ampere_required('push', event, reader)[0])
                reader.assert_not_called()

    def test_workflow_change_on_pr_builds(self):
        # Changes to this workflow itself must trigger the full CUDA builds.
        self.assertTrue(ampere_required(
            'pull_request', PR,
            Mock(return_value=['.github/workflows/compile-iq-sm75.yml']))[0])

    def test_sm75_helper_changes_on_pr_build(self):
        for path in ['tools/bench_sm75_dp4a_vs_s8tc.sh', 'tools/check_ptxas_spills.py']:
            with self.subTest(path=path):
                self.assertTrue(ampere_required('pull_request', PR, Mock(return_value=[path]))[0])

    def test_mixed_change_still_builds(self):
        self.assertTrue(ampere_required('pull_request', PR,
                                       Mock(return_value=['README.md', 'tests/new.cu']))[0])

    def test_manual_build_does_not_need_diff(self):
        reader = Mock()
        self.assertTrue(ampere_required('workflow_dispatch', {}, reader)[0])
        reader.assert_not_called()

    def test_missing_and_zero_endpoints_build_conservatively(self):
        for event in [{}, {'before': '0' * 40, 'after': HEAD},
                      {'before': '--invalid', 'after': HEAD}]:
            with self.subTest(event=event):
                reader = Mock()
                self.assertTrue(ampere_required('push', event, reader)[0])
                reader.assert_not_called()

    def test_diff_failure_builds_conservatively(self):
        reader = Mock(side_effect=subprocess.CalledProcessError(1, ['git']))
        self.assertTrue(ampere_required('pull_request', PR, reader)[0])

    def test_unrecognized_event_builds_conservatively(self):
        self.assertTrue(ampere_required('unknown', {})[0])


class GateTests(unittest.TestCase):
    def test_only_successful_build_or_explicit_no_change_skip_pass(self):
        for filter_result in ['success', 'failure', 'cancelled', 'skipped', '']:
            for required in ['true', 'false', '']:
                for result in ['success', 'failure', 'cancelled', 'skipped', '']:
                    with self.subTest(filter=filter_result, required=required, result=result):
                        expected = (filter_result == 'success' and
                                    (required, result) in [('true', 'success'), ('false', 'skipped')])
                        self.assertEqual(gate_passes(filter_result, required, result), expected)

    def test_gate_cli_propagates_failed_required_build(self):
        for build_result, expected in [('success', 0), ('failure', 1), ('cancelled', 1), ('skipped', 1)]:
            env = dict(os.environ, FILTER_RESULT='success', COMPILE_REQUIRED='true', BUILD_RESULT=build_result)
            result = subprocess.run([sys.executable, str(SCRIPT), 'gate'], env=env,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, expected)


class GitDiffTests(unittest.TestCase):
    def test_deleted_renamed_cuda_and_docs_only_cli(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def git(*args):
                return subprocess.check_output(
                    ['git', '-c', 'user.name=CI fixture', '-c', 'user.email=ci@example.invalid',
                     '-c', 'commit.gpgsign=false', '-c', 'core.hooksPath=' + os.devnull, *args],
                    cwd=root, stderr=subprocess.PIPE, text=True).strip()
            git('init', '--initial-branch=ci-fixture')
            (root/'csrc').mkdir();(root/'docs').mkdir()
            (root/'csrc/kernel.cu').write_text('// fixture\n')
            git('add', '.');git('commit', '-m', 'Initial fixture');base = git('rev-parse', 'HEAD')
            git('mv', 'csrc/kernel.cu', 'docs/kernel.txt');git('commit', '-m', 'Rename fixture')
            head = git('rev-parse', 'HEAD')
            paths = changed_paths(base, head, root)
            self.assertIn('csrc/kernel.cu', paths)
            self.assertIn('docs/kernel.txt', paths)
            self.assertTrue(any(map(affects_cuda_build, paths)))
            (root/'README.md').write_text('Docs-only fixture\n')
            git('add', '.');git('commit', '-m', 'Docs fixture');docs_head = git('rev-parse', 'HEAD')
            payload = root/'event.json';output = root/'output.txt'
            payload.write_text(json.dumps({'pull_request': {'base': {'sha': head}, 'head': {'sha': docs_head}}}))
            result = subprocess.run([sys.executable, str(SCRIPT), 'detect', '--event-name', 'pull_request',
                                     '--event-path', str(payload), '--output', str(output)],
                                    cwd=root, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output.read_text(), 'cuda_build_changed=false\n')

            # A CUDA change added to the base branch after divergence is not a PR change.
            git('checkout', '-b', 'base-advance', head)
            (root/'csrc/upstream.cu').write_text('// upstream-only fixture\n')
            git('add', '.');git('commit', '-m', 'Advance base fixture');advanced_base = git('rev-parse', 'HEAD')
            pr_paths = changed_paths(advanced_base, docs_head, root, merge_base=True)
            self.assertEqual(pr_paths, ['README.md'])
            self.assertFalse(any(map(affects_cuda_build, pr_paths)))



if __name__ == '__main__':
    unittest.main()
