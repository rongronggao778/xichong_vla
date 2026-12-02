"""Offline configuration regression tests: never deploy or connect to a robot."""
import json
from pathlib import Path
import tempfile
import unittest

from agibot.scripts.run_agi2_groot import load_config


class DaggerDeployRootTests(unittest.TestCase):
    def load(self, root):
        config = json.loads(Path(__file__).with_name("config.json").read_text())
        config["robot_deploy_root"] = root
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config))
            return load_config(path)

    def test_dagger_root_allowed(self):
        root = "/data/wxf/vla_runtime/dagger_agi1/bridges/groot_n17_xichong_agi1"
        self.assertEqual(self.load(root)["robot_deploy_root"], root)

    def test_unsafe_roots_rejected(self):
        for root in (
            "relative/bridges/task", "/tmp/task", "/",
            "/data/wxf/vla_runtime/dagger_agi1/bridges_evil/task",
            "/data/wxf/vla_runtime/dagger_agi1/bridges/../outside",
        ):
            with self.subTest(root=root), self.assertRaises(ValueError):
                self.load(root)


if __name__ == "__main__":
    unittest.main()
