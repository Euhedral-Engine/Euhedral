"""ci-device fails a device run that skipped a test or ran none, keeps the engine groups a partition of its modules, and
accounts for every target tagged gpu."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ci_device", ROOT / "scripts/ci-device.py")
ci_device = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci_device)

PASS = "test result: ok. 3 passed; 0 failed; 1 ignored\n"


class OutputTest(unittest.TestCase):
    def test_a_run_of_passing_tests_has_no_problem(self):
        self.assertEqual(ci_device.problems(PASS), [])

    def test_a_skip_that_is_not_allowed_is_a_problem(self):
        output = "test cancel::a ... skipped: euhedral.qwen.rco-artifact names no file\n" + PASS
        found = ci_device.problems(output)
        self.assertEqual(len(found), 1)
        self.assertIn("euhedral.qwen.rco-artifact", found[0])

    def test_a_skip_of_a_measurement_that_was_not_selected_is_allowed(self):
        output = "test hidden::a ... skipped: set EUHEDRAL_HIDDEN_SEQUENCES to the number of requests\n" + PASS
        self.assertEqual(ci_device.problems(output), [])

    def test_a_skip_of_the_dflash2_artifact_is_a_problem(self):
        output = "skipped: euhedral.qwen.dflash2-artifact names no file\n" + PASS
        self.assertEqual(len(ci_device.problems(output)), 1)

    def test_a_skip_with_a_comma_is_a_problem(self):
        output = "with the module cache: skipped, set euhedral.kernel.cache to a directory for it\n" + PASS
        self.assertEqual(len(ci_device.problems(output)), 1)

    def test_a_module_that_started_no_test_is_a_problem_though_another_module_passed(self):
        output = "test cancel::a ... \n" + PASS
        self.assertEqual(ci_device.problems(output, ["cancel", "mtp"]), ["the module mtp ran no test"])
        self.assertEqual(ci_device.problems(output, ["cancel"]), [])

    def test_a_run_that_ran_no_test_is_a_problem(self):
        self.assertEqual(ci_device.problems("test result: ok. 0 passed; 0 failed; 4 ignored\n"), ["the target ran no test"])

    def test_skip_lines_are_counted_by_text(self):
        output = "skipped: a\nskipped: b\nskipped: a\n"
        self.assertEqual(ci_device.skip_counts(output), {"skipped: a": 2, "skipped: b": 1})


class FilterTest(unittest.TestCase):
    def test_a_module_is_selected_by_its_name_and_a_suffix_match_outside_the_group_is_skipped(self):
        every = ["mtp", "prefix_mtp", "sampled_mtp", "state"]
        self.assertEqual(
            ci_device.filters(["mtp", "prefix_mtp"], every),
            ["--test_arg=mtp::", "--test_arg=prefix_mtp::", "--test_arg=--skip=sampled_mtp::"],
        )

    def test_a_module_that_no_name_ends_with_needs_no_skip(self):
        self.assertEqual(ci_device.filters(["state"], ["mtp", "state"]), ["--test_arg=state::"])


class GroupTest(unittest.TestCase):
    def test_every_module_of_the_engine_binary_is_in_exactly_one_engine_group_and_every_gpu_target_is_accounted_for(self):
        ci_device.check()


class TargetTest(unittest.TestCase):
    GROUPS = {"card": [("//rust/crates/a:one_gpu_test", None), ("//rust/crates/a:two_gpu_test", ["m"])]}
    LEFT_OUT = {"//rust/crates/b:big_gpu_test": "needs a checkpoint"}

    def test_a_target_in_a_group_or_left_out_is_accounted_for(self):
        targets = {"//rust/crates/a:one_gpu_test", "//rust/crates/a:two_gpu_test", "//rust/crates/b:big_gpu_test"}
        self.assertEqual(ci_device.target_problems(targets, self.GROUPS, self.LEFT_OUT), [])

    def test_a_gpu_target_in_no_group_and_not_left_out_is_a_problem(self):
        targets = {"//rust/crates/a:one_gpu_test", "//rust/crates/a:two_gpu_test", "//rust/crates/b:big_gpu_test", "//rust/crates/c:new_gpu_test"}
        found = ci_device.target_problems(targets, self.GROUPS, self.LEFT_OUT)
        self.assertEqual(len(found), 1)
        self.assertIn("//rust/crates/c:new_gpu_test", found[0])

    def test_a_target_both_in_a_group_and_left_out_is_a_problem(self):
        left_out = {**self.LEFT_OUT, "//rust/crates/a:one_gpu_test": "a reason"}
        targets = {"//rust/crates/a:one_gpu_test", "//rust/crates/a:two_gpu_test", "//rust/crates/b:big_gpu_test"}
        found = ci_device.target_problems(targets, self.GROUPS, left_out)
        self.assertEqual(len(found), 1)
        self.assertIn("//rust/crates/a:one_gpu_test", found[0])

    def test_a_left_out_label_that_is_no_gpu_target_is_a_problem(self):
        targets = {"//rust/crates/a:one_gpu_test", "//rust/crates/a:two_gpu_test"}
        found = ci_device.target_problems(targets, self.GROUPS, self.LEFT_OUT)
        self.assertEqual(len(found), 1)
        self.assertIn("//rust/crates/b:big_gpu_test", found[0])

    def test_a_grouped_label_that_is_no_gpu_target_is_a_problem(self):
        targets = {"//rust/crates/a:one_gpu_test", "//rust/crates/b:big_gpu_test"}
        found = ci_device.target_problems(targets, self.GROUPS, self.LEFT_OUT)
        self.assertEqual(len(found), 1)
        self.assertIn("//rust/crates/a:two_gpu_test", found[0])

    def test_the_gpu_targets_are_read_from_the_build_files(self):
        self.assertIn("//rust/crates/quantization:gptq_gpu_test", ci_device.gpu_targets())


if __name__ == "__main__":
    unittest.main()
