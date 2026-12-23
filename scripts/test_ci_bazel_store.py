"""The hand-off folder is made once per run, swept when stale, and only a pull request's Bazel commands use it."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ci_bazel_store", ROOT / "scripts/ci-bazel-store.py")
store = importlib.util.module_from_spec(spec)
spec.loader.exec_module(store)

NOW = 10_000_000.0
DAY = store.STALE_SECONDS


class Case(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)

    def folder(self, name, used):
        path = self.root / store.PARENT / name
        path.mkdir(parents=True)
        os.utime(path, (used, used))
        return path

    def marked(self, name, used):
        path = self.folder(name, NOW)
        marker = path / store.MARKER
        marker.touch()
        os.utime(marker, (used, used))
        return path


class MakeTest(Case):
    def test_a_folder_that_exists_is_refused(self):
        store.make(self.root, "7", "1", token="aa")
        with self.assertRaises(FileExistsError):
            store.make(self.root, "7", "1", token="aa")

    def test_two_folders_of_one_run_have_different_names(self):
        first = store.make(self.root, "7", "1")
        second = store.make(self.root, "7", "1")
        self.assertNotEqual(first, second)
        self.assertTrue(store.NAME.fullmatch(first.name))

    def test_a_run_that_is_not_a_number_is_refused(self):
        with self.assertRaises(ValueError):
            store.make(self.root, "../x", "1")

    def test_the_new_folder_is_marked(self):
        self.assertTrue((store.make(self.root, "7", "1") / store.MARKER).is_file())


class SweepTest(Case):
    def test_a_folder_marked_over_a_day_ago_is_deleted(self):
        old = self.marked("1-1-" + "a" * 16, NOW - DAY - 1)
        self.assertEqual(store.sweep(self.root, NOW), [old])
        self.assertFalse(old.exists())

    def test_a_folder_marked_within_a_day_is_kept(self):
        fresh = self.marked("1-1-" + "a" * 16, NOW - DAY + 1)
        self.assertEqual(store.sweep(self.root, NOW), [])
        self.assertTrue(fresh.exists())

    def test_an_old_folder_with_a_fresh_marker_is_kept(self):
        path = self.folder("1-1-" + "a" * 16, NOW - 5 * DAY)
        (path / store.MARKER).touch()
        os.utime(path / store.MARKER, (NOW, NOW))
        self.assertEqual(store.sweep(self.root, NOW), [])

    def test_a_folder_without_a_marker_ages_by_its_own_time(self):
        old = self.folder("1-1-" + "a" * 16, NOW - DAY - 1)
        self.assertEqual(store.sweep(self.root, NOW), [old])

    def test_a_name_that_is_not_a_runs_and_a_link_are_kept(self):
        other = self.folder("keep", NOW - 5 * DAY)
        target = self.folder("2-1-" + "b" * 16, NOW)
        link = self.root / store.PARENT / ("3-1-" + "c" * 16)
        link.symlink_to(target)
        self.assertEqual(store.sweep(self.root, NOW), [])
        self.assertTrue(other.exists() and link.is_symlink())

    def test_no_parent_folder_is_nothing_to_sweep(self):
        self.assertEqual(store.sweep(self.root, NOW), [])


class FlagTest(Case):
    def test_a_pull_request_uses_the_folder_and_marks_it(self):
        path = self.folder("1-1-" + "a" * 16, NOW)
        self.assertEqual(store.flag("pull_request", path), f"--disk_cache={path}")
        self.assertTrue((path / store.MARKER).is_file())

    def test_a_push_and_a_dispatch_use_no_folder(self):
        path = self.folder("1-1-" + "a" * 16, NOW)
        self.assertEqual(store.flag("push", path), "")
        self.assertEqual(store.flag("workflow_dispatch", path), "")

    def test_a_pull_request_with_no_folder_uses_none(self):
        self.assertEqual(store.flag("pull_request", ""), "")

    def test_a_folder_that_is_gone_is_marked_without_error(self):
        store.touch(self.root / "gone")


class SizeTest(Case):
    def test_the_size_is_the_bytes_of_its_files_and_a_missing_folder_is_zero(self):
        path = self.folder("1-1-" + "a" * 16, NOW)
        (path / "a").write_bytes(b"x" * 5)
        (path / "sub").mkdir()
        (path / "sub" / "b").write_bytes(b"y" * 7)
        self.assertEqual(store.size(path), 12)
        self.assertEqual(store.size(self.root / "gone"), 0)


if __name__ == "__main__":
    unittest.main()
