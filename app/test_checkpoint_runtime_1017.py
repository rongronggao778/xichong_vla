"""CPU tests for isolated checkpoint views; never import model or robot APIs."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "runtime"))

from agibot.tools.g2_xichong_checkpoint_runtime import (  # noqa: E402
    MANIFEST_NAME,
    prepare_runtime_checkpoint,
)
from agibot.tools.g2_xichong_policy_identity import checkpoint_identity  # noqa: E402


class RuntimeCheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "checkpoint-5000"
        self.source.mkdir()
        self.backbone = self.root / "models--nvidia--Cosmos-Reason2-2B/snapshots/test-revision"
        self.backbone.mkdir(parents=True)
        self.runtime = self.root / "model_1017/.checkpoint_runtime"
        self.config = {"model_name": "nvidia/Cosmos-Reason2-2B", "action_horizon": 40}
        self.processor = {
            "processor_class": "Gr00tN1d7Processor",
            "processor_kwargs": {"model_name": self.config["model_name"], "use_percentiles": True},
        }
        (self.source / "config.json").write_text(json.dumps(self.config))
        (self.source / "processor_config.json").write_text(json.dumps(self.processor))
        (self.source / "statistics.json").write_text('{"new_embodiment":{}}')
        (self.source / "embodiment_id.json").write_text('{"new_embodiment":10}')
        (self.source / "model.safetensors.index.json").write_text(
            '{"weight_map":{"test":"model-00001-of-00001.safetensors"}}'
        )
        (self.source / "model-00001-of-00001.safetensors").write_bytes(b"original weights")

    def prepare(self):
        return prepare_runtime_checkpoint(
            self.source, self.runtime, backbone_path=self.backbone
        )

    def test_only_backbone_names_change_and_source_files_remain_untouched(self):
        before = {path.name: path.read_bytes() for path in self.source.iterdir()}
        original_identity = checkpoint_identity(self.source)
        view = self.prepare()
        config = json.loads((view / "config.json").read_text())
        processor = json.loads((view / "processor_config.json").read_text())
        self.assertEqual(config.pop("model_name"), str(self.backbone.resolve()))
        self.assertEqual(config, {"action_horizon": 40})
        self.assertEqual(
            processor["processor_kwargs"].pop("model_name"), str(self.backbone.resolve())
        )
        expected_processor = json.loads(json.dumps(self.processor))
        expected_processor["processor_kwargs"].pop("model_name")
        self.assertEqual(processor, expected_processor)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.source.iterdir()})
        self.assertEqual(checkpoint_identity(self.source), original_identity)
        manifest = json.loads((view / MANIFEST_NAME).read_text())
        self.assertEqual(manifest["source_identity"], original_identity)
        self.assertEqual(manifest["runtime_fingerprint"], view.name)

    def test_weights_index_statistics_and_embodiment_link_to_original_files(self):
        view = self.prepare()
        for name in (
            "model-00001-of-00001.safetensors", "model.safetensors.index.json",
            "statistics.json", "embodiment_id.json",
        ):
            with self.subTest(name=name):
                path = view / name
                self.assertTrue(path.is_symlink())
                self.assertEqual(path.resolve(), (self.source / name).resolve())
        self.assertEqual(self.prepare(), view)

    def test_replaced_weights_or_backbone_snapshot_get_a_fresh_view(self):
        first = self.prepare()
        (self.source / "model-00001-of-00001.safetensors").write_bytes(b"replacement weights")
        second = self.prepare()
        self.assertNotEqual(first, second)
        other_backbone = self.backbone.parent / "other-revision"
        other_backbone.mkdir()
        third = prepare_runtime_checkpoint(
            self.source, self.runtime, backbone_path=other_backbone
        )
        self.assertNotEqual(second, third)

    def test_changed_derived_metadata_is_rejected(self):
        view = self.prepare()
        (view / "processor_config.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "metadata changed"):
            self.prepare()

    def test_redirected_weight_link_is_rejected(self):
        view = self.prepare()
        weight = view / "model-00001-of-00001.safetensors"
        weight.unlink()
        weight.symlink_to(self.source / "config.json")
        with self.assertRaisesRegex(RuntimeError, "source link changed"):
            self.prepare()

    def test_parallel_creators_publish_one_complete_view(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            views = list(pool.map(lambda _: self.prepare(), range(8)))
        self.assertEqual(len(set(views)), 1)
        self.assertTrue((views[0] / MANIFEST_NAME).is_file())
        self.assertEqual(list(self.runtime.glob("*.tmp-*")), [])

    def test_snapshot_resolution_is_local_only(self):
        download = MagicMock(return_value=str(self.backbone))
        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=download)}):
            view = prepare_runtime_checkpoint(self.source, self.runtime)
        self.assertTrue(view.is_dir())
        download.assert_called_once_with(
            repo_id="nvidia/Cosmos-Reason2-2B", local_files_only=True
        )


if __name__ == "__main__":
    unittest.main()
