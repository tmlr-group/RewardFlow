"""Check training configuration and launcher arguments without starting training."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "examples/rewardflow_trainer/config"


class RewardFlowLauncherTests(unittest.TestCase):
    def test_resolved_training_defaults(self):
        config = OmegaConf.load(CONFIG_DIR / "alfworld_3b.yaml")
        self.assertEqual(config.algorithm.gamma, 0.9)
        self.assertEqual(config.env.max_steps, 50)
        self.assertEqual(config.trainer.total_epochs, 150)
        self.assertEqual(config.actor_rollout_ref.actor.optim.total_training_steps, 150)
        self.assertEqual(config.env.rollout.n, 8)
        self.assertEqual(config.actor_rollout_ref.rollout.val_kwargs.n, 1)
        self.assertEqual(config.actor_rollout_ref.model.path, "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(config.trainer.resume_mode, "disable")
        self.assertIsNone(config.trainer.resume_from_path)
        self.assertEqual(config.data.train_files, str(Path.home() / "data/verl-agent/text/train.parquet"))

    def capture_launcher(self, name, arguments=(), extra_env=None):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            capture = temp / "calls.jsonl"
            interpreter = temp / "python3"
            interpreter.write_text(f"#!{sys.executable}\nimport json, os, sys\nwith open(os.environ['CAPTURE_FILE'], 'a') as out:\n    out.write(json.dumps({{'args': sys.argv[1:], 'cwd': os.getcwd(), 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES')}}) + '\\n')\n")
            interpreter.chmod(0o755)
            env = {
                **os.environ,
                "PYTHON": str(interpreter),
                "PATH": f"{temp}:{os.environ['PATH']}",
                "CAPTURE_FILE": str(capture),
                "CUDA_VISIBLE_DEVICES": "7,8",
                "REWARDFLOW_EVAL_LOG_DIR": str(temp / "eval logs"),
                **(extra_env or {}),
            }
            subprocess.run(
                ["bash", str(ROOT / "examples/rewardflow_trainer" / name), *arguments],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            return [json.loads(line) for line in capture.read_text().splitlines()]

    def test_engine_and_space_containing_overrides_are_forwarded(self):
        override = "trainer.default_local_dir=/tmp/checkpoints with spaces"
        calls = self.capture_launcher("run_alfworld.sh", ("vllm", override))
        self.assertEqual(len(calls), 2)
        command = calls[1]["args"]
        self.assertEqual(command[:2], ["-m", "verl.trainer.main_ppo"])
        self.assertIn("actor_rollout_ref.rollout.name=vllm", command)
        self.assertNotIn("vllm", command)
        self.assertIn(override, command)
        self.assertIn(str(CONFIG_DIR), command)
        self.assertTrue(all(call["gpu"] == "7,8" for call in calls))

    def test_other_compatibility_launchers_keep_caller_gpu_selection(self):
        for name in ("run_sokoban.sh", "run_webshop.sh", "run_search.sh"):
            with self.subTest(name=name):
                calls = self.capture_launcher(name, ("vllm", "trainer.logger=[console]"))
                command = calls[-1]["args"]
                self.assertIn("trainer.logger=[console]", command)
                self.assertNotIn("vllm", command)
                self.assertTrue(all(call["gpu"] == "7,8" for call in calls))

    def test_seed012_evaluation_never_enters_training(self):
        checkpoint = "/tmp/complete checkpoint/global_step_150"
        calls = self.capture_launcher(
            "eval_alfworld.sh",
            extra_env={"REWARDFLOW_EVAL_CHECKPOINT": checkpoint},
        )
        commands = [call["args"] for call in calls if "verl.trainer.main_ppo" in call["args"]]
        self.assertEqual(len(commands), 3)
        for seed, command in enumerate(commands):
            self.assertIn(f"env.seed={seed}", command)
            self.assertIn("trainer.val_only=True", command)
            self.assertIn("trainer.val_before_train=True", command)
            self.assertIn("trainer.resume_mode=resume_path", command)
            self.assertIn(f"trainer.resume_from_path={checkpoint}", command)

    def test_evaluation_flags_take_precedence_over_user_training_flags(self):
        calls = self.capture_launcher(
            "eval_alfworld.sh",
            ("vllm", "trainer.val_only=False"),
            extra_env={"REWARDFLOW_EVAL_CHECKPOINT": "/tmp/global_step_150"},
        )
        for call in calls:
            command = call["args"]
            if "verl.trainer.main_ppo" in command:
                flags = [arg for arg in command if arg.startswith("trainer.val_only=")]
                self.assertEqual(flags[-1], "trainer.val_only=True")
                self.assertNotIn("vllm", command)


if __name__ == "__main__":
    unittest.main()
