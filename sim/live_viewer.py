"""Watch SmolVLA drive the ElRobot sim live in a MuJoCo window.

    .venv/bin/python live_viewer.py                                   # untrained base model
    .venv/bin/python live_viewer.py --checkpoint checkpoints/sim_run/final
    .venv/bin/python live_viewer.py --stack        # three-cube stacking task

Runs episodes back to back until you close the window. The arm pauses for
~1.7 s while each 50-action chunk is predicted on the CPU, then plays the
first --exec-steps actions in real time (30 Hz). The cube respawns at a new
random spot every episode.

Mouse in the window: left-drag rotates, right-drag pans, scroll zooms.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen camera images for the policy

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

from elrobot_env import DEFAULT_TASK, STACK_TASK, ElRobotSim
from run_policy_sim import autocast, load_policy, obs_to_batch, pick_device


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="lerobot/smolvla_base")
    p.add_argument("--stats-from", type=Path, default=Path("data/sim_pick.parquet"))
    p.add_argument("--task", default=None, help="Task text (default depends on --stack)")
    p.add_argument("--stack", action="store_true",
                   help="Stacking task: green on blue, red on top (success = full stack)")
    p.add_argument("--episode-steps", type=int, default=240, help="Control steps per episode (8 s)")
    p.add_argument("--exec-steps", type=int, default=15)
    p.add_argument("--seed", type=int, default=2000)
    args = p.parse_args()
    if args.task is None:
        args.task = STACK_TASK if args.stack else DEFAULT_TASK

    device = pick_device("auto")
    print(f"loading {args.checkpoint} ...", flush=True)
    policy, stats = load_policy(args.checkpoint, args.stats_from, device)
    from smolvla.normalize import unnormalize_action
    tokens, mask = policy.tokenize_task(args.task, device=device)

    env = ElRobotSim()

    def done() -> bool:
        return env.stack_level() == 2 if args.stack else env.is_success()

    def result() -> str:
        if args.stack:
            return ["nothing stacked", "green on blue", "FULL STACK"][env.stack_level()]
        return f"{'SUCCESS' if env.is_success() else 'not lifted'} (cube z={env.cube_pos()[2]:.3f})"

    episode = 0
    obs = env.reset(seed=args.seed)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.18, 0.08]
        viewer.cam.distance = 0.75
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -25
        viewer.sync()
        print(f"task: '{args.task}'. Close the window to stop.", flush=True)

        while viewer.is_running():
            print(f"\nepisode {episode} (red cube at {np.round(env.cube_pos()[:2], 3)})", flush=True)
            for step in range(0, args.episode_steps, args.exec_steps):
                if not viewer.is_running():
                    break
                batch = obs_to_batch(obs, stats, device)
                batch["observation.language.tokens"] = tokens
                batch["observation.language.attention_mask"] = mask
                t = time.time()
                with autocast(device):
                    chunk = policy.predict_action_chunk(batch)[0].float()
                goals = unnormalize_action(chunk, stats).clamp(0, 1).cpu().numpy()
                print(f"  step {step:3d}: predicted chunk in {time.time() - t:.1f}s, "
                      f"gripper goal {goals[0, 7]:.2f}", flush=True)
                for goal in goals[: args.exec_steps]:
                    tick = time.time()
                    with viewer.lock():
                        obs = env.step(goal)
                    viewer.sync()
                    time.sleep(max(0.0, 1.0 / env.control_hz - (time.time() - tick)))
                if done():
                    break
            print(f"episode {episode}: {result()}", flush=True)
            episode += 1
            with viewer.lock():
                obs = env.reset(seed=args.seed + episode)
            viewer.sync()


if __name__ == "__main__":
    main()
