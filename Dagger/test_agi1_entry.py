"""Local tests; no network, GPU inference or robot commands."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import run_agi1_inference as entry


class EntryTests(unittest.TestCase):
    def test_target_and_full_h16(self):
        _, config, profile = entry.configuration()
        self.assertEqual(config["robot_ssh"], "agi@10.20.17.77")
        self.assertEqual(profile["robot_id"], "G2A0104C300331")
        self.assertEqual(profile["max_actions"], 16)
        self.assertTrue(profile["full_h16"])
        self.assertTrue(profile["coupled_workflow"])

    def test_disabled_execution_stops_before_ssh(self):
        launcher, config, settings = entry.configuration()
        config = dict(config, execution_enabled=False)
        with patch.object(entry, "configuration", return_value=(launcher, config, settings)), patch.object(launcher, "remote") as remote:
            with self.assertRaisesRegex(RuntimeError, "execution disabled"):
                entry.main(["--execute"])
            remote.assert_not_called()

    def test_station_template_cannot_authorize_motion(self):
        _, config, profile = entry.configuration()
        config["execution_enabled"] = True
        profile = dict(profile, station_reference_status="UNVERIFIED_AGI1_STATION")
        with self.assertRaisesRegex(ValueError, "not calibrated"):
            entry.require_execution(config, profile)

    def test_bundle_has_new_identity(self):
        launcher, config, _ = entry.configuration()
        _, manifest, _ = launcher.make_bundle(config)
        self.assertEqual(manifest["robot_id"], entry.ROBOT_ID)
        self.assertIn("g2_joint_anchored_trajectory.py", manifest["files"])
        self.assertIn("g2_prepare_xichong_agi1.py", manifest["files"])
        for path in (entry.RUNTIME / "agibot").rglob("*.py"):
            self.assertNotIn("G2A0104C300543", path.read_text())

    def test_direct_execution_arms_prewarmed_executor_before_client(self):
        launcher = (entry.RUNTIME / "agibot/scripts/run_agi2_groot.py").read_text()
        direct = launcher.index('if client is None:')
        arm = launcher.index('start_info = arm_executor_session()', direct)
        client = launcher.index('client = launch(', arm)
        self.assertLess(direct, arm)
        self.assertLess(arm, client)

    def test_original_sources_unchanged(self):
        manifest = json.loads((entry.HERE / "source_manifest.json").read_text())
        repo = Path(manifest["source_repository"])
        for name, digest in manifest["original_sha256"].items():
            self.assertEqual(hashlib.sha256((repo / name).read_bytes()).hexdigest(), digest, name)

    def test_dry_run_from_other_directory(self):
        result = subprocess.run(
            [sys.executable, str(entry.HERE / "run_agi1_inference.py"), "--dry-run"],
            cwd="/tmp",
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["validation"], "PASS_LOCAL_ONLY")

    def test_execute_runs_idempotent_robot_preflight_before_supervisor(self):
        launcher, _, _ = entry.configuration()
        from agibot.robot import run_agi2_inference as supervised
        from agibot.tools.g2_xichong_policy_contract import XichongPolicyContract

        original_guard = supervised.REMOTE_GUARD
        try:
            with (
                patch.object(
                    XichongPolicyContract, "validate_checkpoint", return_value={"status": "ok"}
                ),
                patch.object(launcher, "make_bundle", return_value=(b"bundle", {}, "release1")),
                patch.object(launcher, "remote") as remote,
                patch.object(entry, "configure_resident_policy", return_value=True) as resident,
                patch.object(supervised, "main", return_value=0) as run,
            ):
                self.assertEqual(entry.main(["--execute"]), 0)
                self.assertEqual(remote.call_count, 2)
                prepare_command = remote.call_args_list[1].args[1]
                self.assertEqual(prepare_command[:2], ["bash", "-lc"])
                self.assertIn("g2_prepare_xichong_agi1.py", prepare_command[2])
                resident.assert_called_once()
                run.assert_called_once_with(["--coupled-workflow"])
        finally:
            supervised.REMOTE_GUARD = original_guard


if __name__ == "__main__":
    unittest.main()
