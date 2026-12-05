# ElRobot MuJoCo sim + SmolVLA (CPU, AMD-friendly)

A MuJoCo simulation of the ElRobot follower arm (built from
`norma-core/hardware/elrobot/simulation/elrobot_follower.urdf`) with a cube
pick-and-lift task, a scripted expert that records training episodes, and
SmolVLA fine-tuning and inference using norma-core's own `smolvla` package.

Everything runs on this laptop with no NVIDIA GPU:
- **Physics:** MuJoCo on the CPU.
- **Rendering:** EGL via Mesa (radeonsi) on the AMD GPU, about 750 frames/s at 224×224.
- **Policy:** PyTorch CPU build, so no ROCm is needed.

## Quick start

```bash
cd ~/Projects/Elrobot/sim

# 0. Look at the scene interactively (opens a window)
.venv/bin/python -m mujoco.viewer --mjcf elrobot_scene.xml

# 1. Record scripted demonstration episodes (about 3.6 s each)
.venv/bin/python record_episodes.py --episodes 50 --out data/sim_pick.parquet

# 2. Fine-tune SmolVLA on them (CPU: about 3.3 s/step at batch 2)
.venv/bin/python train_sim.py --parquets data/sim_pick.parquet --steps 2000 --batch-size 2

# 3. Run the fine-tuned policy closed-loop in the sim (writes MP4s)
.venv/bin/python run_policy_sim.py --checkpoint checkpoints/sim_run/final --episodes 5
```

Watch a policy live in a MuJoCo window (episodes repeat until you close it):

```bash
.venv/bin/python live_viewer.py                 # pick up the red cube
.venv/bin/python live_viewer.py --stack         # stack green on blue, red on top
.venv/bin/python live_viewer.py --stack --checkpoint checkpoints/sim_run/final
.venv/bin/python live_viewer.py --stack --task "put the red cube on the blue cube"
```

The scene has three cubes, all graspable with the 5 cm gripper opening:
blue 4.4 cm, green 3.5 cm, red 3 cm. `ElRobotSim.stack_level()` returns 0
(nothing stacked), 1 (green on blue) or 2 (full stack). The scripted recorder
still records the red-cube pick-and-lift task; the other cubes are just
distractors there.

To check the pipeline with the untrained base model:
`run_policy_sim.py --checkpoint lerobot/smolvla_base --stats-from data/sim_pick.parquet`.

## Files

| File | What it does |
|---|---|
| `build_scene.py` | URDF → `elrobot_scene.xml`: floor, three cubes, cameras (stand ~1 ft tall, gripper/wrist, plus top/side debug views; edit `STAND_CAMERA_POS` to match your stand), position servos (2.94 Nm, matching the URDF effort limit), fingertip collision pads, `grasp` site |
| `elrobot_env.py` | `ElRobotSim`: `reset(seed)`, `step(goal_norm[8])`, observations (8 normalized joints + stand and wrist images), success check, IK |
| `record_episodes.py` | IK-scripted expert → parquet in norma-core's SmolVLA format, plus a preview MP4 |
| `train_sim.py` | CPU fine-tune of `lerobot/smolvla_base` for 8 joints |
| `run_policy_sim.py` | Closed-loop policy evaluation in the sim |

## Conventions

- **Joint order:** `rev_motor_01..07` (arm), then `rev_motor_08` (gripper: 0 = open with a 5 cm gap, 1 = closed).
- **State and action:** each joint normalized to 0..1 over its URDF limits, written to the parquet as `position_norm` and `goal_norm`.
- **Cameras:** `cam0` is the stand camera and `cam1` the gripper (wrist) camera, both 224×224. Control rate is 30 Hz.

## Measured on this laptop (Ryzen, 14 GB RAM, Radeon 680M / RX 6500M)

| | |
|---|---|
| Scripted episode recording | ~3.6 s per episode, 50/50 succeed |
| SmolVLA inference (50-action chunk, 10 flow steps) | ~1.7 s |
| SmolVLA training, batch 2 | ~3.3 s/step; total RAM in use peaked at 13.5 GB of 14 GB, most of it other open programs, so close the browser first |

## Limits and next steps

- **The sim is not calibrated to the real arm.** Normalization uses URDF
  limits; the real robot normalizes over each servo's calibrated range, and
  joint directions may differ (for example joint 2 on the leader). Map and
  check each joint before using a sim-trained policy on hardware.
- **Collision is simplified.** Links use convex hulls; the jaws use box
  fingertip pads. The arm doesn't collide with itself.
- **CPU training is only good for small runs.** For real fine-tunes use an
  NVIDIA GPU with norma-core's `smolvla_py/scripts/train.py` (set
  `STATE_DIM`/`ACTION_DIM` to 8), which reads the same parquet files.
- **pi0.5** (3.6B parameters, 14.5 GB) doesn't fit this machine; it needs a
  ≥16 GB NVIDIA GPU for inference.
