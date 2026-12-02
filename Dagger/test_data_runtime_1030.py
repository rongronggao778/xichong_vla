"""Filesystem configuration tests only; no SSH, MQTT, GDK, or robot motion."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "data_runtime_launcher", HERE / "runtime/agibot/scripts/run_agi2_groot.py"
)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
DATA_ROOT = "/data/wxf/vla_runtime/model_1030_faststart/bridges/groot_n17_xichong_agi1"


class DataRuntimeTests(unittest.TestCase):
    def load(self, root):
        config = json.loads((HERE / "config.json").read_text())
        config["robot_deploy_root"] = root
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config))
            return launcher.load_config(path)

    def test_new_runtime_uses_data_partition_and_same_model(self):
        config = launcher.load_config(HERE / "config.json")
        self.assertEqual(config["robot_deploy_root"], DATA_ROOT)
        self.assertEqual(
            config["model_path"],
            "/home/minth/xichong_agi1_model_1030_local/models/model_1030",
        )

    def test_original_runtime_root_remains_supported(self):
        root = "/home/agi/vla_ct/bridges/groot_n17_xichong_agi1"
        self.assertEqual(self.load(root)["robot_deploy_root"], root)

    def test_data_root_has_isolated_release_run_and_resident_namespaces(self):
        root = Path(self.load(DATA_ROOT)["robot_deploy_root"])
        for name in ("releases", "runs", "resident"):
            self.assertEqual((root / name).parent, root)
        self.assertEqual(root.name, "groot_n17_xichong_agi1")

    def test_invalid_or_parent_traversal_paths_are_still_rejected(self):
        for root in (
            "relative/bridges/robot",
            "/data/wxf/vla_runtime/model_1030/bridges/../robot",
            "/data/wxf/vla_runtime/model_1030/bridges_other/robot",
            "/tmp/robot",
        ):
            with self.subTest(root=root), self.assertRaises(ValueError):
                self.load(root)


if __name__ == "__main__":
    unittest.main()
