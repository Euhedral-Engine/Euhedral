"""The cache-filling workflow can be started by a push to an integration branch and by nothing else."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lint_warm_cache", ROOT / "scripts/lint-warm-cache.py")
lint_warm_cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lint_warm_cache)

GOOD = """name: warm-cache
on:
  push:
    branches: ["rust/next*"]
jobs:
  warm:
    runs-on: x
"""


class LintTest(unittest.TestCase):
    def test_a_push_to_the_integration_branches_alone_is_clean(self):
        self.assertEqual(lint_warm_cache.lint(GOOD), [])

    def test_a_pull_request_trigger_is_refused(self):
        text = GOOD.replace("on:\n", "on:\n  pull_request:\n    types: [labeled]\n")
        self.assertEqual(len(lint_warm_cache.lint(text)), 1)

    def test_a_dispatch_or_a_call_is_refused(self):
        for event in ("workflow_dispatch", "workflow_call", "schedule"):
            text = GOOD.replace("on:\n", f"on:\n  {event}:\n")
            self.assertEqual(len(lint_warm_cache.lint(text)), 1, event)

    def test_the_inline_form_with_a_pull_request_is_refused(self):
        self.assertEqual(len(lint_warm_cache.lint("on: [push, pull_request]\njobs: {}\n")), 2)

    def test_a_push_to_another_branch_or_every_branch_is_refused(self):
        self.assertEqual(len(lint_warm_cache.lint(GOOD.replace('"rust/next*"', '"main"'))), 1)
        self.assertEqual(len(lint_warm_cache.lint(GOOD.replace('    branches: ["rust/next*"]\n', ""))), 1)

    def test_a_tag_filter_is_refused(self):
        text = GOOD.replace("    branches", "    tags: [v1]\n    branches")
        self.assertEqual(len(lint_warm_cache.lint(text)), 1)


class CallerTest(unittest.TestCase):
    def test_a_workflow_that_calls_the_cache_filling_one_is_found(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "warm-cache.yaml").write_text(GOOD)
            (directory / "ci.yaml").write_text("jobs:\n  x:\n    uses: ./.gitea/workflows/warm-cache.yaml\n")
            (directory / "other.yaml").write_text("jobs:\n  x:\n    runs-on: y\n")
            self.assertEqual(lint_warm_cache.callers(directory), ["ci.yaml"])


if __name__ == "__main__":
    unittest.main()
