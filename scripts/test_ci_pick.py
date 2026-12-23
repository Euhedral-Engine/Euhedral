"""Tests of scripts/ci-pick.py over recorded `bazel query` output: which groups a change reaches, and that every doubt runs
every group."""

import importlib.util
import subprocess
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ci_pick = load("ci-pick")
DEVICE = ci_pick.load_device()
TABLE = {
    "binaries": {"//rust/crates/engine:device_test": "rust/crates/engine/tests/device/main.rs"},
    "jobs": {"card-light": ["kernels", "engine-rig"], "card-rco": ["engine-small"]},
    "groups": {
        "kernels": {"targets": ["//rust/crates/cuda:device_test"]},
        "engine-rig": {"targets": [], "binary": "//rust/crates/engine:device_test", "modules": ["rig"]},
        "engine-small": {"targets": [], "binary": "//rust/crates/engine:device_test", "modules": ["small"]},
    },
}
PACKAGES = {"rust/crates/cuda", "rust/crates/engine", "rust/crates/kernels_dep"}
FILES = {f"{package}/BUILD.bazel" for package in PACKAGES}
CUDA_TEST = "//rust/crates/cuda:device_test"
RIG = "//rust/crates/engine:device_engine_rig_test"
SMALL = "//rust/crates/engine:device_engine_small_test"


def is_file(path):
    return path in FILES


def graph(*edges):
    body = "".join(f'  "{user}" -> "{used}"\n' for user, used in edges)
    return f'digraph mygraph {{\n  node [shape=box];\n{body}}}\n'


# The output of `bazel query --output=graph --nograph:factored --noimplicit_deps 'rdeps(//..., set(<a source file>), 1)'`, as Bazel wrote it.
RECORDED_GRAPH = """digraph mygraph {
  node [shape=box];
  "//rust/crates/engine:euhedral_inference_engine"
  "//rust/crates/engine:euhedral_inference_engine" -> "//rust/crates/engine:src/lib.rs"
  "//rust/crates/engine:src/lib.rs"
}
"""


class Recorded:
    """A `query` that answers from recorded outputs and remembers what it was asked."""

    def __init__(self, graph_text, reached):
        self.graph_text, self.reached, self.asked = graph_text, reached, []

    def __call__(self, expression, output):
        self.asked.append(expression)
        return self.graph_text if output == "graph" else "\n".join(self.reached)


class PickTest(unittest.TestCase):
    def pick(self, paths, graph_text="", reached=()):
        query = Recorded(graph_text, reached)
        picks, why = ci_pick.pick(paths, TABLE, is_file, query, DEVICE)
        return picks, why, query

    def test_a_change_reaches_the_groups_whose_targets_depend_on_it(self):
        used = graph(("//rust/crates/engine:engine", "//rust/crates/engine:src/lib.rs"))
        picks, _, query = self.pick(["rust/crates/engine/src/lib.rs"], used, [RIG, SMALL])
        self.assertEqual(picks, {"card-light": ["engine-rig"], "card-rco": ["engine-small"]})
        self.assertIn("//rust/crates/engine:src/lib.rs", query.asked[0])

    def test_the_labels_a_file_is_used_by_are_read_from_the_recorded_graph(self):
        self.assertEqual(ci_pick.used_labels(RECORDED_GRAPH), {"//rust/crates/engine:src/lib.rs"})

    def test_a_job_none_of_whose_groups_is_reached_gets_none(self):
        used = graph(("//rust/crates/cuda:cuda", "//rust/crates/cuda:src/a.rs"))
        picks, _, _ = self.pick(["rust/crates/cuda/src/a.rs"], used, [CUDA_TEST])
        self.assertEqual(picks, {"card-light": ["kernels"], "card-rco": []})

    def test_documents_alone_reach_no_group_and_ask_nothing(self):
        picks, _, query = self.pick(["docs/evaluation/TESTING.md", "docs/a.png"])
        self.assertEqual(picks, {"card-light": [], "card-rco": []})
        self.assertEqual(query.asked, [])

    def test_a_global_file_runs_every_group(self):
        for path in [
            "MODULE.bazel", ".bazelrc", "rust/Cargo.toml", "rust/Cargo.lock", "mise.toml", "bazel/defs.bzl", "BUILD.bazel",
            ".gitea/workflows/ci.yaml", "scripts/ci-device-groups.json", "native/src/x.zig", "rust/kernels/a.cu",
            "rust/rust-toolchain.toml", "rust/crates/engine/Cargo.toml",
        ]:
            with self.subTest(path=path):
                picks, why, _ = self.pick([path])
                self.assertIsNone(picks)
                self.assertIn(path, why)

    def test_a_path_in_no_package_runs_every_group(self):
        picks, why, _ = self.pick(["somewhere/else/file.rs"])
        self.assertIsNone(picks)
        self.assertIn("no package", why)

    def test_a_file_that_no_target_uses_runs_every_group(self):
        used = graph(("//rust/crates/engine:engine", "//rust/crates/engine:src/lib.rs"))
        picks, why, _ = self.pick(["rust/crates/engine/src/lib.rs", "rust/crates/engine/data/x.bin"], used)
        self.assertIsNone(picks)
        self.assertIn("x.bin", why)

    def test_a_changed_build_file_asks_about_its_whole_package(self):
        used = graph()
        picks, _, query = self.pick(["rust/crates/cuda/BUILD.bazel"], used, [CUDA_TEST])
        self.assertEqual(picks["card-light"], ["kernels"])
        self.assertIn("//rust/crates/cuda:all", query.asked[1])

    def test_too_many_paths_run_every_group(self):
        picks, _, _ = self.pick([f"rust/crates/cuda/src/{n}.rs" for n in range(ci_pick.MAX_PATHS + 1)])
        self.assertIsNone(picks)

    def test_a_failed_query_is_not_a_pick(self):
        def broken(expression, output):
            raise subprocess.CalledProcessError(1, "bazel")

        with self.assertRaises(subprocess.CalledProcessError):
            ci_pick.pick(["rust/crates/cuda/src/a.rs"], TABLE, is_file, broken, DEVICE)


    def test_a_readme_that_a_target_includes_reaches_its_groups_and_one_that_none_does_runs_nothing(self):
        used = graph(("//rust/crates/cuda:cuda", "//rust/crates/cuda:README.md"))
        picks, _, _ = self.pick(["rust/crates/cuda/README.md"], used, [CUDA_TEST])
        self.assertEqual(picks["card-light"], ["kernels"])
        picks, _, _ = self.pick(["rust/crates/cuda/README.md"], graph(), [])
        self.assertEqual(picks, {"card-light": [], "card-rco": []})
        picks, _, _ = self.pick(["notes/README.md"])
        self.assertEqual(picks, {"card-light": [], "card-rco": []})


class BaseTest(unittest.TestCase):
    def test_the_newest_tested_commit_is_the_base(self):
        answers = {"c": 1, "b": 0, "a": 0}
        self.assertEqual(ci_pick.newest_tested(["c", "b", "a"], answers.get), "b")

    def test_an_answer_that_cannot_be_had_gives_no_base(self):
        answers = {"c": 1, "b": 2, "a": 0}
        self.assertIsNone(ci_pick.newest_tested(["c", "b", "a"], answers.get))

    def test_no_tested_commit_gives_no_base(self):
        self.assertIsNone(ci_pick.newest_tested(["b", "a"], lambda commit: 1))


class LinesTest(unittest.TestCase):
    def test_an_event_other_than_a_pull_request_runs_every_group(self):
        for event in ("push", "workflow_dispatch", ""):
            with self.subTest(event=event):
                lines = ci_pick.pick_lines(event, "abc", "rust/a.rs", "1")
                self.assertTrue(all(line.partition("=")[2] not in ("", "none") for line in lines), lines)

    def test_a_pull_request_without_a_tested_base_runs_every_group(self):
        lines = ci_pick.pick_lines("pull_request", "", "rust/a.rs", "1")
        self.assertTrue(all(line.partition("=")[2] != "none" for line in lines), lines)

    def test_a_list_that_lost_a_path_or_is_empty_runs_every_group(self):
        for changed, count in (("", "0"), ("rust/a.rs", "2"), ("rust/a.rs", "")):
            with self.subTest(changed=changed, count=count):
                lines = ci_pick.pick_lines("pull_request", "abc", changed, count)
                self.assertTrue(all(line.partition("=")[2] not in ("", "none") for line in lines), lines)


if __name__ == "__main__":
    unittest.main()
