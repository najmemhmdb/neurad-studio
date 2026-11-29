# NeuRAD snapshot resets

The `neurad-reset` preset uses global reset steps **[4000, 8000, 12000]**
and 20,000 iterations (global steps 0–19,999 on a fresh run). Camera
optimization is enabled with `SO3xR3`. Ordinary `neurad` has no resets.

Reset behavior is adapted from the `sensor_calibration` branch of
[Najme's trainer](https://github.com/najmemhmdb/neurad-studio/blob/sensor_calibration/nerfstudio/engine/trainer.py),
retrieved on 2026-11-19. The linked `cameras/camera_optimizers.py` does not
contain the training reset machinery.

At each reset:

- Keep pipeline tensors whose names contain `camera_optimizer.`, including
  learned extrinsics and fixed timing offsets.
- Restore other scene parameters and buffers to their setup snapshot.
- Rebuild **all** optimizers, including the camera optimizers, and restore
  their snapshot state, scheduler state, and gradient-scaler state. On a
  fresh run this clears Adam history and restarts LR warmup.
- Clear early-stopping/checkpoint metric trackers.
- Skip training, callbacks, evaluation and regular saving on that global
  step, matching the source. The global step counter continues.

The fresh run therefore has 19,997 training iterations. Mixed precision can
skip individual optimizer updates additionally.

Only reset behavior is imported. Camera/ray correction, model architecture,
losses, camera learning rates, scheduler warmups/horizons and existing
evaluation behavior are not changed. The source's freezing/alternate-training
logic and inactive resolution-change option are not imported.

One necessary correction to the source is included: snapshot copying does
not mutate source lists and copies tensor storage. The upstream helper can
clear live scheduler `base_lrs`, requiring an immediate reset at step 0 to
recover. This implementation starts normally at step 0 and first resets at
4,000, as requested. No step-0 reset is inserted.

## Resume semantics

As in the source, the snapshot is captured **after checkpoint loading**.
A resumed run therefore uses the loaded scene/Adam/scheduler state as its
reset baseline, not the original fresh-run initialization. This is not
an exact continuation of the original reset experiment. A resume also runs
`max_num_iterations` additional global steps; reset steps are absolute.

## Usage

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /data/marsh/miniconda3/envs/neurad/bin/python -u \
  -m nerfstudio.scripts.train neurad-reset \
  --experiment-name najme-reset-4000 \
  --output-dir outputs/najme-reset-4000 \
  --pipeline.ray-patch-size 128 128 \
  --pipeline.model.use-camopt-in-eval True \
  --pipeline.datamanager.num-processes 0 \
  --pipeline.datamanager.max-thread-workers 1 \
  pandaset-data --data ./data/pandaset --sequence 028
```

The camera optimizer retains its existing shared `calib_results/` plotting
paths. This reset-only port does not add a `camera-optimizer.results-dir`
option. Training has not been launched by this change.

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 /data/marsh/miniconda3/envs/neurad/bin/python \
  -m unittest discover -s tests/engine -p test_training_reset.py -v
```

Synthetic tests exercise real trainer setup and iterations, camera retention,
scene/buffer restoration, optimizer/scheduler restoration, non-mutating
snapshot capture, starting without a step-0 reset, disabled resets, skipped
reset steps, final saving, and checkpoint-derived resume behavior. A CUDA
version of the state-restoration test runs when CUDA is available.
