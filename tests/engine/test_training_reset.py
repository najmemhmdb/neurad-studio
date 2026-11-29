"""Exercise the real trainer's reset behavior on a small scene, without PandaSet or a GPU."""

import copy
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Type
from unittest.mock import patch

import torch
from torch import nn

from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.engine.trainer import Trainer, TrainerConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.utils import writer


class TinyPipeline(nn.Module):
    def __init__(self, config, device, **kwargs):
        super().__init__()
        self.model = nn.Module()
        self.model.camera_optimizer = nn.Module()
        self.model.camera_optimizer.extrinsics_trans = nn.Parameter(torch.zeros(2, 3))
        self.model.camera_optimizer.extrinsics_rot = nn.Parameter(torch.zeros(2, 3))
        self.model.camera_optimizer.register_buffer("offsets", torch.ones(2, 1))
        self.model.field = nn.Linear(3, 3)
        self.model.register_buffer("scene_buffer", torch.ones(1))
        self.to(device)
        self.datamanager = SimpleNamespace(
            train_dataset=object(), eval_dataset=None, get_train_rays_per_batch=lambda: 2
        )
        self.steps = []
        self.callback_steps = []

    def get_param_groups(self):
        return {
            "fields": list(self.model.field.parameters()),
            "camera_opt_trans": [self.model.camera_optimizer.extrinsics_trans],
            "camera_opt_rot": [self.model.camera_optimizer.extrinsics_rot],
        }

    def get_train_loss_dict(self, step):
        self.steps.append(step)
        cam = self.model.camera_optimizer
        output = self.model.field(torch.ones_like(cam.extrinsics_trans) + cam.extrinsics_trans + cam.extrinsics_rot)
        loss = (output - 2).square().mean()
        return output, {"loss": loss}, {}, cam.extrinsics_trans.detach().clone(), torch.zeros_like(cam.extrinsics_trans)

    def get_training_callbacks(self, attributes):
        return [TrainingCallback(
            [TrainingCallbackLocation.AFTER_TRAIN_ITERATION], lambda step: self.callback_steps.append(step)
        )]

    def load_pipeline(self, state, step):
        self.load_state_dict(state)


@dataclass
class TinyPipelineConfig(VanillaPipelineConfig):
    _target: Type = field(default_factory=lambda: TinyPipeline)


class TrainingResetTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        writer.EVENT_WRITERS.clear()
        writer.EVENT_STORAGE.clear()
        sleep = patch("nerfstudio.engine.trainer.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def make_trainer(self, name="run", steps=None, iterations=6, checkpoint=None, device="cpu"):
        config = TrainerConfig(
            method_name="reset-test", experiment_name=name, timestamp="test",
            output_dir=Path(self.temp.name), pipeline=TinyPipelineConfig(),
            reset_at_steps=[2, 4] if steps is None else steps,
            max_num_iterations=iterations, load_checkpoint=checkpoint,
            vis="tensorboard", save_only_latest_checkpoint=False,
            optimizers={
                group: {
                    "optimizer": AdamOptimizerConfig(lr=0.01),
                    "scheduler": ExponentialDecaySchedulerConfig(
                        lr_final=0.001, max_steps=20, warmup_steps=2, lr_pre_warmup=0.002
                    ),
                }
                for group in ("fields", "camera_opt_trans", "camera_opt_rot")
            },
        )
        config.machine.device_type = device
        config.logging.local_writer.enable = False
        config.viewer.quit_on_train_completion = True
        config.steps_per_save = 0
        trainer = Trainer(config)
        trainer.setup()
        return trainer

    def assert_state_equal(self, a, b):
        if torch.is_tensor(a):
            torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_state_equal(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_state_equal(x, y)
        else:
            self.assertEqual(a, b)

    def check_restore(self, device):
        trainer = self.make_trainer(device=device)
        baseline = copy.deepcopy(trainer._reset_snapshot)
        # A real update must work before the first reset; snapshotting must not corrupt base_lrs.
        trainer.train_iteration(0)
        self.assertTrue(trainer.optimizers.optimizers["camera_opt_trans"].state)
        self.assertFalse(torch.equal(trainer.pipeline.model.field.weight.cpu(), baseline["pipeline"]["model.field.weight"]))
        self.assert_state_equal(trainer._reset_snapshot, baseline)
        with torch.no_grad():
            trainer.pipeline.model.scene_buffer.add_(5)
        camera = copy.deepcopy(trainer.pipeline.model.camera_optimizer.state_dict())
        trainer._reset_model_and_optimizers()
        self.assert_state_equal(trainer.pipeline.model.camera_optimizer.state_dict(), camera)
        for key, value in trainer.pipeline.state_dict().items():
            if "camera_optimizer." not in key:
                self.assert_state_equal(value, baseline["pipeline"][key])
        for name, optimizer in trainer.optimizers.optimizers.items():
            self.assert_state_equal(optimizer.state_dict(), baseline["optimizers"][name])
        for name, scheduler in trainer.optimizers.schedulers.items():
            self.assert_state_equal(scheduler.state_dict(), baseline["schedulers"][name])
        trainer.train_iteration(1)

    def test_restore_preserves_cameras_and_restarts_scene_adam_and_lr(self):
        self.check_restore("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_restore(self):
        self.check_restore("cuda")

    def test_loop_skips_only_scheduled_steps_and_keeps_global_callbacks(self):
        trainer = self.make_trainer()
        trainer.train()
        self.assertEqual(trainer.pipeline.steps, [0, 1, 3, 5])
        self.assertEqual(trainer.pipeline.callback_steps, [0, 1, 3, 5])
        self.assertTrue((trainer.checkpoint_dir / "step-000000005.ckpt").exists())

    def test_disabled_resets_do_not_capture_a_snapshot(self):
        trainer = self.make_trainer(steps=[], iterations=2)
        self.assertIsNone(trainer._reset_snapshot)
        trainer.train()
        self.assertEqual(trainer.pipeline.steps, [0, 1])

    def test_resume_retains_upstream_checkpoint_derived_reset_baseline(self):
        first = self.make_trainer(steps=[], iterations=2)
        first.train()
        checkpoint = first.checkpoint_dir / "step-000000001.ckpt"
        resumed = self.make_trainer(name="resume", checkpoint=checkpoint, steps=[4])
        self.assertEqual(resumed._start_step, 2)
        baseline = copy.deepcopy(resumed._reset_snapshot)
        self.assertTrue(baseline["optimizers"]["camera_opt_trans"]["state"])
        resumed.train_iteration(2)
        camera = copy.deepcopy(resumed.pipeline.model.camera_optimizer.state_dict())
        resumed._reset_model_and_optimizers()
        self.assert_state_equal(resumed.pipeline.model.camera_optimizer.state_dict(), camera)
        self.assert_state_equal(resumed.pipeline.model.field.weight, baseline["pipeline"]["model.field.weight"])
        self.assert_state_equal(resumed.optimizers.optimizers["camera_opt_trans"].state_dict(),
                                baseline["optimizers"]["camera_opt_trans"])

    def test_preset_has_exact_requested_schedule_without_changing_vanilla(self):
        from nerfstudio.configs.method_configs import method_configs
        reset = method_configs["neurad-reset"]
        vanilla = method_configs["neurad"]
        self.assertEqual(reset.reset_at_steps, [4000, 8000, 12000])
        self.assertEqual(reset.max_num_iterations, 20000)
        self.assertEqual(reset.pipeline.model.camera_optimizer.mode, "SO3xR3")
        self.assertEqual(vanilla.reset_at_steps, [])
        self.assertEqual(reset.optimizers, vanilla.optimizers)


if __name__ == "__main__":
    unittest.main()
