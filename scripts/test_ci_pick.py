"""Tests of scripts/ci-pick.py over recorded `bazel query` output: which groups a change reaches, and that every doubt runs
every group."""

import importlib.util
import os
import subprocess
import tempfile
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
    "jobs": {"card-light": ["kernels", "quantization", "engine-rig"], "card-rco": ["engine-small"]},
    "groups": {
        "kernels": {"targets": ["//rust/crates/cuda:device_test"]},
        "quantization": {"targets": ["//rust/crates/quantization:gptq_gpu_test"]},
        "engine-rig": {"targets": [], "binary": "//rust/crates/engine:device_test", "modules": ["rig"]},
        "engine-small": {"targets": [], "binary": "//rust/crates/engine:device_test", "modules": ["small"]},
    },
}
PACKAGES = {"rust/crates/cuda", "rust/crates/engine", "rust/crates/kernels_dep", "rust/crates/quantization"}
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

    def test_a_change_of_the_quantization_crate_reaches_its_group_beside_the_others_of_the_job(self):
        used = graph(("//rust/crates/quantization:quantization", "//rust/crates/quantization:src/chain.rs"))
        picks, _, _ = self.pick(["rust/crates/quantization/src/chain.rs"], used, ["//rust/crates/quantization:gptq_gpu_test"])
        self.assertEqual(picks, {"card-light": ["quantization"], "card-rco": []})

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
            "native/src/embedding/kernels.cu", "native/src/common/pdl.cuh", "native/native-products.json",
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


class History:
    """A branch of commits with their parents, trees and runs, asked with the rule of ci-landed.py."""

    def __init__(self):
        self.parents, self.tree, self.runs = {}, {}, {}

    def commit(self, name, parents=(), tree=None):
        self.parents[name], self.tree[name] = list(parents), tree or name
        return name

    def landing(self, name, first, head, green=True):
        """A merge of `head` (a pull request head with the same tree) into `first`, with a green land run of the head."""
        self.commit(head, [first], tree=name)
        self.runs[head] = [{"head_sha": head, "path": "ci.yaml@refs", "event": "pull_request", "status": "completed",
                            "conclusion": "success" if green else "failure"}]
        return self.commit(name, [first, head], tree=name)

    def push_run(self, name):
        self.runs[name] = [{"head_sha": name, "path": "ci.yaml@refs", "event": "push", "status": "completed",
                            "conclusion": "success"}]

    def code(self, commit, on_main=False):
        reason = LANDED.verdict(commit, on_main, self.parents[commit], self.tree.get, lambda c: self.runs.get(c, []))
        return 0 if reason is None else 1


LANDED = load("ci-landed")


class ChainTest(unittest.TestCase):
    def base(self, history, chain, on_main=()):
        return ci_pick.newest_tested(chain, lambda commit: history.code(commit, commit in on_main))

    def test_the_second_of_two_landings_in_a_row_is_diffed_from_the_first(self):
        history = History()
        history.commit("m0")
        first = history.landing("l1", "m0", "h1")
        second = history.landing("l2", first, "h2")
        self.assertEqual(self.base(history, [second, first, "m0"]), "l2")
        self.assertEqual(self.base(history, [first, "m0"]), "l1")

    def test_a_commit_that_got_there_without_a_land_run_is_stepped_over(self):
        history = History()
        history.commit("m0")
        first = history.landing("l1", "m0", "h1")
        history.commit("u", [first])
        self.assertEqual(self.base(history, ["u", first, "m0"]), "l1")

    def test_a_landing_with_no_green_land_run_is_not_a_base(self):
        history = History()
        history.commit("m0")
        first = history.landing("l1", "m0", "h1", green=False)
        self.assertIsNone(self.base(history, [first, "m0"]))

    def test_a_promoted_main_is_a_base_through_its_push_run(self):
        history = History()
        history.commit("m0")
        history.commit("m1", ["m0"])
        history.push_run("m1")
        self.assertEqual(self.base(history, ["m1", "m0"], on_main={"m1", "m0"}), "m1")
        self.assertIsNone(self.base(history, ["m0"], on_main={"m0"}))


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


class InputFilterTest(unittest.TestCase):
    """`changes` runs the source jobs for every change except the listed non-inputs, so an input nobody listed cannot be
    skipped. The list stays short, and no path the picker calls global may be in it."""

    def specs(self):
        text = (SCRIPTS.parent / ".gitea/workflows/ci.yaml").read_text()
        line = next(line for line in text.splitlines() if line.strip().startswith("non_inputs=("))
        return line.split("(", 1)[1].rsplit(")", 1)[0].replace("'", "").split()

    def test_the_filter_only_excludes_documents_and_github_files(self):
        self.assertEqual(sorted(self.specs()), [":(exclude,glob).github/**", ":(exclude,glob)docs/**"])

    def test_no_global_path_of_the_picker_is_excluded(self):
        for spec in self.specs():
            prefix = spec.removeprefix(":(exclude,glob)").removesuffix("**")
            self.assertFalse(ci_pick.is_global(prefix + "x"), spec)

    def test_git_reports_every_change_outside_the_list_and_none_inside_it(self):
        def git(directory, *args):
            return subprocess.run(["git", "-C", directory, *args], capture_output=True, text=True)

        with tempfile.TemporaryDirectory() as directory:
            env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
            subprocess.run(["git", "init", "-q", directory], check=True)
            for name in ("config/a.yaml", "native/src/b.cuh", "docs/c.md", ".github/d.yaml", "scripts/e.json"):
                (Path(directory) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(directory) / name).write_text("0")
            git(directory, "add", ".")
            subprocess.run(["git", "-C", directory, "commit", "-q", "-m", "base"], check=True, env=env)
            for name, differs in (("config/a.yaml", True), ("native/src/b.cuh", True), ("scripts/e.json", True), ("docs/c.md", False), (".github/d.yaml", False)):
                (Path(directory) / name).write_text("1")
                code = git(directory, "diff", "--quiet", "HEAD", "--", ".", *self.specs()).returncode
                self.assertEqual(code, 1 if differs else 0, name)
                git(directory, "checkout", "--", name)
