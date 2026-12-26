"""ci-device fails a device run that skipped a test or ran none, keeps the engine groups a partition of its modules, and
accounts for every target tagged gpu."""

import importlib.util
import os
import subprocess
import tempfile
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

    def test_a_skip_of_the_dflash2_artifact_is_a_problem(self):
        output = "skipped: euhedral.qwen.dflash2-artifact names no file\n" + PASS
        self.assertEqual(len(ci_device.problems(output)), 1)

    def test_a_count_of_skips_in_a_statistics_line_is_no_problem(self):
        output = "cache: Some(Stats { captures: 12, skipped: 0, failed: 0, evictions: 0, restores: 5 })\n" + PASS
        self.assertEqual(ci_device.problems(output), [])

    def test_a_skip_reason_that_begins_with_a_count_is_a_problem(self):
        output = "skipped: 1 required model is missing\n" + PASS
        self.assertEqual(
            ci_device.problems(output),
            ["a test skipped, and device tests must run: skipped: 1 required model is missing"],
        )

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


class GroupWrapperTest(unittest.TestCase):
    def test_a_group_runs_ordinary_and_ignored_cases_in_its_modules(self):
        wrapper = ROOT / "rust/crates/engine/tests/device_group.sh"
        gpu_args = [
            line.split("=", 1)[1]
            for line in (ROOT / ".bazelrc").read_text().splitlines()
            if line.startswith("test:gpu --test_arg=")
        ]
        with tempfile.TemporaryDirectory() as runfiles:
            binary = Path(runfiles) / "device_test"
            binary.write_text(
                '#!/usr/bin/env bash\n'
                '[[ "$1" == chosen:: && "$2" == --include-ignored && "$3" == --nocapture && "$#" == 3 ]] || exit 1\n'
                'printf "%s\\n" "chosen::ordinary" "chosen::ignored"\n'
            )
            binary.chmod(0o755)
            result = subprocess.run(
                ["bash", str(wrapper), binary.name, "chosen::", *gpu_args],
                env={**os.environ, "TEST_SRCDIR": runfiles},
                capture_output=True,
                text=True,
                check=True,
            )
        self.assertEqual(result.stdout.splitlines(), ["chosen::ordinary", "chosen::ignored"])


BIN = "//rust/crates/engine:device_test"


def table(jobs, groups):
    return {"binaries": {BIN: "x"}, "jobs": jobs, "groups": groups}


def group(modules):
    return {"targets": [], "binary": BIN, "modules": modules}


class TableTest(unittest.TestCase):
    def test_a_table_that_partitions_the_modules_has_no_problem(self):
        found = ci_device.table_problems(
            table({"a": ["x"], "b": ["y"]}, {"x": group(["m1"]), "y": group(["m2"])}), {BIN: ["m1", "m2"]}
        )
        self.assertEqual(found, [])

    def test_a_module_in_no_group_is_a_problem(self):
        found = ci_device.table_problems(table({"a": ["x"]}, {"x": group(["m1"])}), {BIN: ["m1", "m2"]})
        self.assertEqual(len(found), 1)
        self.assertIn("in no group: ['m2']", found[0])

    def test_a_module_in_two_groups_is_a_problem(self):
        found = ci_device.table_problems(
            table({"a": ["x", "y"]}, {"x": group(["m1"]), "y": group(["m1"])}), {BIN: ["m1"]}
        )
        self.assertEqual(len(found), 1)
        self.assertIn("m1 of", found[0])

    def test_a_group_in_no_job_or_two_jobs_is_a_problem(self):
        groups = {"x": group(["m1"]), "y": group(["m2"])}
        found = ci_device.table_problems(table({"a": ["x"], "b": ["x"]}, groups), {BIN: ["m1", "m2"]})
        self.assertEqual(len(found), 2)

    def test_a_module_the_binary_does_not_declare_is_a_problem(self):
        found = ci_device.table_problems(table({"a": ["x"]}, {"x": group(["m1", "gone"])}), {BIN: ["m1"]})
        self.assertEqual(len(found), 1)
        self.assertIn("gone", found[0])


class NeedsTest(unittest.TestCase):
    def test_a_variable_a_group_needs_and_the_environment_lacks_is_a_problem(self):
        t = table({"a": ["x", "y"]}, {"x": {**group(["m1"]), "needs": ["ART", "LIB"]}, "y": group(["m2"])})
        found = ci_device.missing_needs(t, "a", {"ART": "/file", "LIB": ""})
        self.assertEqual(len(found), 1)
        self.assertIn("LIB", found[0])
        self.assertIn("x", found[0])

    def test_a_group_left_out_of_the_run_needs_nothing(self):
        t = table({"a": ["x", "y"]}, {"x": {**group(["m1"]), "needs": ["ART"]}, "y": group(["m2"])})
        self.assertEqual(ci_device.missing_needs(t, "a", {}, only=["y"]), [])

    def test_a_table_group_needing_the_artifacts_of_its_tests_names_them(self):
        t = ci_device.load_table()
        self.assertEqual(ci_device.missing_needs(t, "card-draft", {"EUHEDRAL_TEST_QWEN_RCO_ARTIFACT": "/f"}),
                         ["the group engine-draft needs EUHEDRAL_TEST_QWEN_DFLASH2_ARTIFACT, which is not set"])


class LabelTest(unittest.TestCase):
    def test_a_group_with_a_binary_runs_its_target_after_its_whole_targets(self):
        t = table({"a": ["x"]}, {"x": {"targets": ["//p:t"], "binary": BIN, "modules": ["m1"]}})
        self.assertEqual(
            ci_device.job_targets(t, "a"), [("//p:t", None), ("//rust/crates/engine:device_x_test", ["m1"])]
        )

    def test_the_command_runs_one_invocation_with_one_test_at_a_time(self):
        t = table({"a": ["x", "y"]}, {"x": {"targets": ["//p:t"]}, "y": {"targets": ["//q:u"]}})
        self.assertEqual(
            ci_device.bazel_command(t, "a", ["--disk_cache=d"]),
            ["bazel", "test", "--config=gpu", "--local_test_jobs=1", "--notest_keep_going", "--disk_cache=d", "//p:t", "//q:u"],
        )


class CacheTest(unittest.TestCase):
    def test_a_pull_request_with_a_writable_cache_uses_the_shared_store(self):
        with tempfile.TemporaryDirectory() as folder:
            flags = ci_device.disk_cache_flags("pull_request", Path(folder))
            self.assertEqual(flags[0], f"--disk_cache={folder}/bazel-disk")
            self.assertIn("--experimental_disk_cache_gc_idle_delay=0s", flags)
            self.assertEqual(len(flags), 3)

    def test_a_push_a_dispatch_and_a_missing_cache_use_no_disk_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(ci_device.disk_cache_flags("push", Path(folder)), [])
            self.assertEqual(ci_device.disk_cache_flags("workflow_dispatch", Path(folder)), [])
            self.assertEqual(ci_device.disk_cache_flags("pull_request", Path(folder) / "gone"), [])


class GroupTest(unittest.TestCase):
    def test_every_module_of_the_engine_binary_is_in_exactly_one_group_and_every_gpu_target_is_accounted_for(self):
        ci_device.check()


class TargetTest(unittest.TestCase):
    TABLE = {
        "binaries": {"//rust/crates/e:device_test": "x.rs"},
        "groups": {"card": {"targets": ["//rust/crates/a:one_gpu_test", "//rust/crates/a:two_gpu_test"]}},
        "left_out": {"//rust/crates/b:big_gpu_test": "needs a checkpoint"},
    }
    ALL = {"//rust/crates/a:one_gpu_test", "//rust/crates/a:two_gpu_test", "//rust/crates/b:big_gpu_test"}

    def problems(self, targets, **changes):
        return ci_device.target_problems(targets, {**self.TABLE, **changes})

    def test_a_target_in_a_group_or_left_out_is_accounted_for(self):
        self.assertEqual(self.problems(self.ALL), [])

    def test_a_device_binary_counts_as_grouped(self):
        self.assertEqual(self.problems(self.ALL | {"//rust/crates/e:device_test"}), [])

    def test_a_gpu_target_in_no_group_and_not_left_out_is_a_problem(self):
        found = self.problems(self.ALL | {"//rust/crates/c:new_gpu_test"})
        self.assertEqual(len(found), 1)
        self.assertIn("//rust/crates/c:new_gpu_test", found[0])

    def test_a_target_both_in_a_group_and_left_out_is_a_problem(self):
        left_out = {**self.TABLE["left_out"], "//rust/crates/a:one_gpu_test": "a reason"}
        found = self.problems(self.ALL, left_out=left_out)
        self.assertEqual(len(found), 1)
        self.assertIn("//rust/crates/a:one_gpu_test", found[0])

    def test_a_left_out_label_that_is_no_gpu_target_is_a_problem(self):
        found = self.problems(self.ALL - {"//rust/crates/b:big_gpu_test"})
        self.assertEqual(len(found), 1)
        self.assertIn("//rust/crates/b:big_gpu_test", found[0])

    def test_a_grouped_label_that_is_no_gpu_target_is_a_problem(self):
        found = self.problems(self.ALL - {"//rust/crates/a:two_gpu_test"})
        self.assertEqual(len(found), 1)
        self.assertIn("//rust/crates/a:two_gpu_test", found[0])

    def test_the_gpu_targets_are_read_from_the_build_files(self):
        self.assertIn("//rust/crates/quantization:gptq_gpu_test", ci_device.gpu_targets())


if __name__ == "__main__":
    unittest.main()
