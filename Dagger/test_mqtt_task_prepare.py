"""Static/unit checks for the MQTT controller PREPARE step; no robot or network."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import agi1_xichong_mqtt_worker as worker
import run_agi1_mqtt_task as task


class MqttTaskPrepareTests(unittest.TestCase):
    def test_worker_and_task_are_pinned_to_existing_h4x2_profile(self):
        config, profile = worker.static_checks()
        self.assertEqual(config["robot_ssh"], "agi@10.20.17.77")
        self.assertEqual(worker.PROFILE.name, "profile_h4x2.json")
        self.assertEqual(worker.RUNNER.name, "run_agi1_inference_h4x2.sh")
        self.assertEqual(task.PROFILE.resolve(), worker.PROFILE.resolve())
        self.assertEqual(profile["horizon_profile"], "H4_x2")
        self.assertEqual(profile["max_actions"], 4)
        self.assertEqual(profile["interpolation_substeps_per_model_action"], 2)
        self.assertEqual(profile["interpolation_control_period_s"], 0.1)
        self.assertEqual(profile["stationary_settle_ms"], 200)
        self.assertEqual(profile["max_observation_age_ms"], 750)
        self.assertEqual(profile["max_planning_ms"], 500)

    def test_resident_release_bundles_h4x2_profile(self):
        config = json.loads(worker.CONFIG.read_text())
        with (
            patch(
                "agibot.scripts.run_agi2_groot.make_bundle",
                return_value=(b"bundle", {"files": []}, "h4-release"),
            ) as make_bundle,
            patch("agibot.scripts.run_agi2_groot.remote"),
        ):
            release, _ = worker.prepare_resident_release(config)
        self.assertEqual(release.name, "h4-release")
        make_bundle.assert_called_once_with(config)
        from agibot.scripts import run_agi2_groot as launcher

        self.assertEqual(
            launcher.ROBOT_FILES["continuous_profile.json"].resolve(),
            worker.PROFILE.resolve(),
        )

    def test_prepare_verifies_controller_before_passive_bridge(self):
        report = {
            "status": "PASS_PREPARED_CONTROLLER",
            "trajectory_commands": 0,
            "gripper_commands": 0,
            "collision_configuration_preserved": True,
            "collision_after": {"is_enable": False, "sensitivity": 3},
        }
        completed = subprocess.CompletedProcess(
            [], 0, stdout=("AGI1_PREFLIGHT=" + json.dumps(report) + "\n").encode()
        )
        config = {"robot_ssh": "agi@10.20.17.77"}
        release = Path("/home/agi/vla_ct/releases/test")

        with patch("agibot.scripts.run_agi2_groot.remote", return_value=completed) as remote:
            self.assertEqual(task.prepare_robot_controller(config, release), report)

        command = remote.call_args.args[1]
        self.assertEqual(command[:2], ["bash", "-lc"])
        self.assertIn(str(release), command[2])
        self.assertIn("g2_prepare_xichong_agi1.py", command[2])
        self.assertIn("--phase prepare", command[2])
        self.assertEqual(remote.call_args.kwargs["timeout"], 20)

    def test_mqtt_prepare_preserves_collision_policy_and_never_sets_software_latch(self):
        preflight = (task.RUNTIME / "agibot/robot/g2_prepare_xichong_agi1.py").read_text()
        self.assertIn('if phase == "prepare":', preflight)
        self.assertIn('report["collision_configuration_preserved"] = True', preflight)
        self.assertIn("m.SetCollisionDetectionConfigRequest()", preflight)
        self.assertIn('default="enabled"', preflight)
        self.assertIn('request.config.is_enable = args.native_collision == "enabled"', preflight)
        self.assertIn("request.config.sensitivity = 3", preflight)
        self.assertIn("request.config.enable_dynamic_threshold = False", preflight)
        self.assertNotIn("CommonRequest(data=0)", preflight)
        self.assertIn("settle_deadline = time.monotonic() + 4.0", preflight)
        self.assertIn(
            'phase != "start" and soft_stop_was_active and int(state.mode) == 0',
            preflight,
        )
        self.assertNotIn('phase != "start" and not soft_stop_was_active', preflight)

    def test_prepare_rejects_non_ready_report(self):
        completed = subprocess.CompletedProcess(
            [], 0, stdout=b'AGI1_PREFLIGHT={"status":"FAILED_PREFLIGHT"}\n'
        )
        with patch("agibot.scripts.run_agi2_groot.remote", return_value=completed):
            with self.assertRaisesRegex(RuntimeError, "was not ready"):
                task.prepare_robot_controller({}, Path("/tmp/release"))

    def test_policy_client_is_warm_but_executor_submission_is_start_gated(self):
        launcher = (task.RUNTIME / "agibot/scripts/run_agi2_groot.py").read_text()
        policy_client = launcher.index(
            "client = launch(", launcher.index("if activation_file is not None")
        )
        activation = launcher.index("while not activation_file.exists()")
        health_check = launcher.index("start_info = arm_executor_session()", activation)
        gate_open = launcher.index('policy_gate.write_text("START', health_check)
        self.assertLess(policy_client, activation)
        self.assertLess(activation, health_check)
        self.assertLess(health_check, gate_open)

        client = (task.RUNTIME / "agibot/scripts/run_agi2_continuous.py").read_text()
        wait_gate = client.index("while not start_gate.exists()")
        first_submit_loop = client.index("for _ in range(maximum)")
        self.assertLess(wait_gate, first_submit_loop)

    def test_worker_resident_observation_and_tunnel_are_reused(self):
        worker = (task.HERE / "agi1_xichong_mqtt_worker.py").read_text()
        launcher = (task.RUNTIME / "agibot/scripts/run_agi2_groot.py").read_text()
        runtime = (task.RUNTIME / "agibot/deploy/agi2_groot_n17/robot_runtime.py").read_text()
        observation = (
            task.RUNTIME / "agibot/robot/g2_groot_right_observation_bridge.py"
        ).read_text()

        self.assertIn("def start_resident_robot_bridge", worker)
        self.assertIn("start_resident_robot_bridge(config, resident_release)", worker)
        self.assertIn('"AGI1_RESIDENT_ROBOT_BRIDGE": "1"', worker)
        self.assertIn('"AGI1_CONTINUOUS_PROFILE_OVERRIDE": str(PROFILE)', worker)
        self.assertIn(
            'resident_robot_bridge = os.environ.get("AGI1_RESIDENT_ROBOT_BRIDGE")', launcher
        )
        self.assertIn('runtime_options.append("--external-observation")', launcher)
        self.assertIn("if not args.external_observation:", runtime)
        startup = observation[observation.index("def main() -> None:") :]
        self.assertNotIn("source.snapshot(enforce_sync=False)", startup)

    def test_worker_keeps_robot_runtime_out_of_idle_and_starts_it_on_prepare(self):
        source = (task.HERE / "agi1_xichong_mqtt_worker.py").read_text()
        policy = source.index("policy_process, policy_log = start_policy(config)")
        ready = source.index("model_ready.set()", policy)
        task_loop = source.index("while True:", ready)
        bridge = source.index(
            "start_resident_robot_bridge(config, resident_release)", task_loop
        )
        executor = source.index(
            "execution_slot = start_execution_slot(config, resident_release)", task_loop
        )
        prepared = source.index('"PREPARED",', executor)
        wait_start = source.index("while not start_requested.is_set()", prepared)
        controller_prepare = source.index(
            "prepare_robot_controller(config, resident_release)", wait_start
        )
        activation = source.index('execution_slot.activation_path.write_text("START', wait_start)
        cleanup_executor = source.index(
            "stop_execution_slot(config, execution_slot)", activation
        )
        cleanup_bridge = source.index("stop_resident_robot_bridge(", cleanup_executor)
        done_publish = source.index("publish(task_id, status, **detail)", cleanup_bridge)
        self.assertLess(policy, ready)
        self.assertLess(ready, task_loop)
        self.assertLess(task_loop, bridge)
        self.assertLess(bridge, executor)
        self.assertLess(executor, prepared)
        self.assertLess(prepared, wait_start)
        self.assertLess(controller_prepare, activation)
        self.assertLess(activation, cleanup_executor)
        self.assertLess(cleanup_executor, cleanup_bridge)
        self.assertLess(cleanup_bridge, done_publish)
        self.assertIn('"AGI1_CONTROLLER_PREPARED": "1"', source)
        self.assertIn("robot_side_services_ready=True", source)
        idle = source[ready:task_loop]
        self.assertNotIn("start_resident_robot_bridge", idle)
        self.assertNotIn("start_execution_slot", idle)

    def test_execution_slot_is_no_motion_and_waits_for_start(self):
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            process = MagicMock()
            process.poll.return_value = None

            def launch(*_args, **kwargs):
                prepared = Path(kwargs["env"]["AGI1_PREPARED_FILE"])
                prepared.write_text(
                    json.dumps({"status": "PREPARED", "remote_run": "/remote/run"})
                )
                return process

            fake_uuid = MagicMock(hex="0123456789abcdef")
            with (
                patch.object(worker, "STATE_DIR", state_dir),
                patch.object(worker.uuid, "uuid4", return_value=fake_uuid),
                patch.object(worker.subprocess, "Popen", side_effect=launch) as popen,
            ):
                slot = worker.start_execution_slot({}, Path("/remote/release"), timeout_s=1)

            env = popen.call_args.kwargs["env"]
            self.assertEqual(env["AGI1_CONTROLLER_PREPARED"], "1")
            self.assertFalse(slot.activation_path.exists())
            self.assertTrue(slot.prepared_path.exists())
            self.assertIs(slot.process, process)
            slot.log_stream.close()

    def test_task_runner_skips_duplicate_prepare_for_worker_owned_slot(self):
        release = "/home/agi/vla_ct/bridges/groot_n17_xichong_agi1/releases/0123456789abcdef"
        with (
            patch.dict(
                os.environ,
                {
                    "AGI1_EXTERNAL_POLICY": "1",
                    "AGI1_RESIDENT_RELEASE": release,
                    "AGI1_CONTROLLER_PREPARED": "1",
                },
                clear=False,
            ),
            patch.object(task, "prepare_robot_controller") as prepare,
            patch("agibot.robot.run_agi2_inference.main", return_value=0) as inference,
        ):
            self.assertEqual(task.main(), 0)
        prepare.assert_not_called()
        inference.assert_called_once_with(["--coupled-workflow"])

    def test_executor_prewarms_without_motion_and_arms_only_after_start(self):
        worker = (task.HERE / "agi1_xichong_mqtt_worker.py").read_text()
        executor = (task.RUNTIME / "agibot/robot/g2_groot_continuous.py").read_text()
        client = (task.RUNTIME / "agibot/scripts/run_agi2_continuous.py").read_text()
        launcher = (task.RUNTIME / "agibot/scripts/run_agi2_groot.py").read_text()

        self.assertIn('state.update(ready=False, status="PREWARMED")', executor)
        self.assertIn('request.get("op") == "arm_session"', executor)
        self.assertIn('dict(op="arm_session")', launcher)
        self.assertIn('info.get("status") == "PREWARMED"', client)
        self.assertIn("def passive_feedback", executor)
        self.assertIn('if info.get("status") != "PREWARMED":', client)
        self.assertIn('"AGI1_FAST_COMPLETION": "1"', worker)
        self.assertIn("result_observed.wait(timeout=0.5)", executor)
        self.assertIn("for warm_attempt in range(1, 4)", executor)
        self.assertIn("retryable_planner_warmup_error", executor)
        self.assertLess(
            executor.index("for warm_attempt in range(1, 4)"),
            executor.index("sending = ctx.Process"),
        )
        self.assertIn("if fast_completion and args.mode.startswith", launcher)
        self.assertIn("publish_fast_completion(completion_file", launcher)
        self.assertIn('"AGI1_COMPLETION_FILE": str(completion_path)', worker)
        activation = launcher.index("while not activation_file.exists()")
        mqtt_arm = launcher.index("start_info = arm_executor_session()", activation)
        gate_open = launcher.index('policy_gate.write_text("START', mqtt_arm)
        self.assertLess(activation, mqtt_arm)
        self.assertLess(mqtt_arm, gate_open)

    def test_fast_completion_accepts_only_verified_terminal_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "completed.json"
            valid = {
                "status": "PASS_COUPLED_WORKFLOW_MODEL_STATIONARY",
                "task_completed": True,
                "acknowledgement": "endpoint_verified_watchdog_clear_gdk_released",
            }
            path.write_text(json.dumps(valid))
            self.assertEqual(worker.read_fast_completion(path), valid)
            for changed in (
                {**valid, "task_completed": False},
                {**valid, "status": "FAILED_CONTINUOUS"},
                {**valid, "acknowledgement": "motion_ack_only"},
            ):
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(RuntimeError, "fast-completion proof"):
                    worker.read_fast_completion(path)


if __name__ == "__main__":
    unittest.main()
