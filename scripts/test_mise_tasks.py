"""Mise task names and the deployment entrypoint are part of the operator contract."""

import tomllib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class MiseTasksTest(unittest.TestCase):
    def test_common_build_optimization_and_deployment_tasks_exist(self):
        data = tomllib.loads((ROOT / "mise.toml").read_text())
        tasks = data["tasks"]
        expected = {
            "native-test", "rust-check", "rust-test", "rust-native", "rust-native-verify", "deploy", "test-deploy",
        }
        self.assertLessEqual(expected, tasks.keys())
        self.assertFalse(any("gradlew" in str(task.get("run")) for task in tasks.values()))
        self.assertNotIn("java", data["tools"])
        self.assertNotIn("gradle", data["tools"])
        self.assertIn("scripts/deploy-main.py", tasks["deploy"]["run"])
        self.assertNotIn("docker-run", tasks)
        self.assertIn('arg "<file>"', tasks["deploy"]["usage"])
        self.assertIn('${usage_file?}', tasks["deploy"]["run"])


if __name__ == "__main__":
    unittest.main()
