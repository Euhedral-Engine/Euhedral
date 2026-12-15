"""The trigger lint holds ci.yaml to the land rule: a pull request runs only on the label land, a push tests nothing."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lint_ci_triggers", ROOT / "scripts/lint-ci-triggers.py")
lint_ci_triggers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lint_ci_triggers)

GOOD = """name: ci
on:
  pull_request:
    types: [labeled]
  push:
    branches: ["rust/next*"]
  workflow_dispatch:
concurrency:
  group: ${{ contains(github.event.changes.added_labels.*.name, 'land') }}
  cancel-in-progress: true
jobs:
  changes:
    if: contains(github.event.changes.added_labels.*.name, 'land')
    runs-on: x
  rust:
    needs: changes
    if: contains(github.event.changes.added_labels.*.name, 'land') && needs.changes.outputs.rust == 'true'
    runs-on: x
  landed:
    needs: changes
    if: github.event_name == 'push'
    runs-on: x
  gate-ok:
    if: always() && (github.event_name != 'pull_request' || contains(github.event.changes.added_labels.*.name, 'land'))
    runs-on: x
  land-guard:
    needs:
      - changes
      - rust
      - landed
      - gate-ok
    if: always()
    runs-on: x
"""


def broken(old, new):
    assert old in GOOD, old
    return lint_ci_triggers.lint(GOOD.replace(old, new))


class LintCiTriggersTest(unittest.TestCase):
    def test_the_repository_ci_passes(self):
        self.assertEqual(lint_ci_triggers.lint((ROOT / ".gitea/workflows/ci.yaml").read_text()), [])

    def test_the_model_passes(self):
        self.assertEqual(lint_ci_triggers.lint(GOOD), [])

    def test_a_pull_request_on_every_push_fails(self):
        self.assertEqual(len(broken("    types: [labeled]\n", "")), 1)
        self.assertEqual(len(broken("types: [labeled]", "types: [opened, synchronize]")), 1)

    def test_a_path_filter_fails(self):
        self.assertEqual(len(broken("    types: [labeled]\n", "    types: [labeled]\n    paths:\n      - rust/**\n")), 1)

    def test_a_push_to_main_or_any_branch_fails(self):
        self.assertEqual(len(broken('["rust/next*"]', '[main, "rust/next*"]')), 1)
        self.assertEqual(len(broken('    branches: ["rust/next*"]\n', "")), 1)

    def test_no_push_trigger_passes(self):
        self.assertEqual(lint_ci_triggers.lint(GOOD.replace('  push:\n    branches: ["rust/next*"]\n', "")), [])

    def test_a_job_not_gated_on_land_fails(self):
        self.assertEqual(len(broken("    if: contains(github.event.changes.added_labels.*.name, 'land')\n", "")), 1)
        self.assertEqual(len(broken("    if: contains(github.event.changes.added_labels.*.name, 'land') && needs", "    if: needs")), 1)

    def test_a_label_term_that_is_not_a_top_level_conjunct_fails(self):
        land = "contains(github.event.changes.added_labels.*.name, 'land')"
        for old, new in (
            ("    if: " + land + "\n", "    if: always() || " + land + "\n"),
            ("    if: " + land + "\n", "    if: " + land + " || needs.changes.result == 'success'\n"),
            ("    if: " + land + "\n", "    if: !" + land + "\n"),
            ("    if: " + land + "\n", "    if: (always() || " + land + ") && true\n"),
            ("    if: github.event_name == 'push'\n", "    if: github.event_name == 'push' || always()\n"),
        ):
            self.assertEqual(len(broken(old, new)), 1, new)

    def test_a_label_term_in_a_trailing_comment_does_not_count(self):
        land = "contains(github.event.changes.added_labels.*.name, 'land')"
        self.assertEqual(len(broken("    if: " + land + "\n", "    if: always() # && " + land + "\n")), 1)
        self.assertEqual(broken("    if: " + land + "\n", "    if: " + land + " # the label\n"), [])
        self.assertEqual(broken("    if: " + land + "\n", "    if: github.ref != '#x' && " + land + "\n"), [])

    def test_a_label_term_in_a_conjunction_passes(self):
        land = "contains(github.event.changes.added_labels.*.name, 'land')"
        self.assertEqual(broken("    if: " + land + "\n", "    if: always() && " + land + "\n"), [])
        self.assertEqual(broken("    if: " + land + "\n", "    if: ${{ " + land + " && true }}\n"), [])

    def test_a_missing_guard_fails(self):
        self.assertEqual(len(broken('  land-guard:\n    needs:\n      - changes\n      - rust\n      - landed\n      - gate-ok\n    if: always()\n    runs-on: x\n', "")), 1)

    def test_a_guard_must_end_the_run(self):
        no_if = '  land-guard:\n    needs:\n      - changes\n      - rust\n      - landed\n      - gate-ok\n    if: always()\n    runs-on: x\n'.replace("    if: always()\n", "")
        self.assertEqual(len(broken('  land-guard:\n    needs:\n      - changes\n      - rust\n      - landed\n      - gate-ok\n    if: always()\n    runs-on: x\n', no_if)), 1)
        no_rust = '  land-guard:\n    needs:\n      - changes\n      - rust\n      - landed\n      - gate-ok\n    if: always()\n    runs-on: x\n'.replace("      - rust\n", "")
        problems = broken('  land-guard:\n    needs:\n      - changes\n      - rust\n      - landed\n      - gate-ok\n    if: always()\n    runs-on: x\n', no_rust)
        self.assertEqual(len(problems), 1)
        self.assertIn("rust", problems[0])
        self.assertEqual(len(broken('  land-guard:\n    needs:\n      - changes\n      - rust\n      - landed\n      - gate-ok\n    if: always()\n    runs-on: x\n', '  land-guard:\n    needs:\n      - changes\n      - rust\n      - landed\n      - gate-ok\n    if: always()\n    runs-on: x\n'.replace("    needs:\n      - changes\n      - rust\n      - landed\n      - gate-ok\n", ""))), 1)

    def test_a_guard_with_a_flow_list_of_needs_passes(self):
        flow = "  land-guard:\n    needs: [changes, rust, landed, gate-ok]\n    if: always()\n    runs-on: x\n"
        self.assertEqual(broken('  land-guard:\n    needs:\n      - changes\n      - rust\n      - landed\n      - gate-ok\n    if: always()\n    runs-on: x\n', flow), [])

    def test_a_long_concurrency_block_fails(self):
        self.assertEqual(len(broken("group: ${{", "group: " + "x" * 200 + "${{")), 1)

    def test_the_block_that_gitea_refused_fails(self):
        old = (
            "  group: ci-${{ github.event_name }}-${{ github.event.pull_request.number || (github.event_name == 'push' && github.sha)"
            " || github.ref }}-${{ contains(github.event.changes.added_labels.*.name, 'land') && 'land' || 'other' }}\n"
            "  cancel-in-progress: ${{ github.event_name == 'pull_request' }}\n"
        )
        problems = lint_ci_triggers.lint(GOOD.replace("  group: ${{ contains(github.event.changes.added_labels.*.name, 'land') }}\n  cancel-in-progress: true\n", old))
        self.assertEqual(len(problems), 1)
        self.assertIn("varchar(255)", problems[0])

    def test_a_concurrency_group_that_cannot_tell_a_land_run_fails(self):
        self.assertEqual(len(broken("group: ${{ contains(github.event.changes.added_labels.*.name, 'land') }}", "group: x")), 1)


if __name__ == "__main__":
    unittest.main()
