"""Run a SmolVLA policy closed-loop in the ElRobot MuJoCo sim (CPU).

    # pipeline check with the untrained base model (stats from a sim dataset):
    .venv/bin/python run_policy_sim.py --checkpoint lerobot/smolvla_base \
        --stats-from data/sim_pick.parquet --episodes 1

    # a fine-tuned checkpoint (contains its own stats.safetensors):
    .venv/bin/python run_policy_sim.py --checkpoint checkpoints/sim_run/final --episodes 5

Each control step the policy sees the stand + wrist (gripper) camera images, the 8 normalized
joint positions and the task text, and predicts a chunk of 50 future joint
goals; the first --exec-steps of them are executed before predicting again.
Writes an MP4 per episode and prints success and timing.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from elrobot_env import CAMERAS, DEFAULT_TASK, ElRobotSim

IMAGE_KEYS = tuple(f"observation.images.cam{i}" for i in range(len(CAMERAS)))
N_JOINTS = 8


def pick_device(name: str = "auto") -> torch.device:
    """'auto' = CUDA if available (e.g. FAU cluster), else CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def autocast(device: torch.device):
    """bfloat16 autocast on CUDA (as norma-core's train.py does); no-op on CPU."""
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def load_policy(checkpoint: str, stats_from: Path | None, device: torch.device):
    from smolvla import SmolVLAPolicy
    from smolvla.stats import compute_stats, load_stats

    ckpt = Path(checkpoint)
    if ckpt.exists() and (ckpt / "stats.safetensors").exists():
        stats = load_stats(ckpt / "stats.safetensors")
    elif stats_from is not None:
        from smolvla.dataset import PickAndPlaceDataset
        ds = PickAndPlaceDataset([stats_from], image_keys=IMAGE_KEYS)
        stats = compute_stats(ds._state, ds._action)
    else:
        raise SystemExit("No stats.safetensors in the checkpoint; pass --stats-from <dataset.parquet>.")

    policy = SmolVLAPolicy.from_pretrained(
        checkpoint,
        config_overrides={"image_keys": list(IMAGE_KEYS), "state_dim": N_JOINTS,
                          "action_dim": N_JOINTS, "load_vlm_weights": False, "empty_cameras": 0},
        strict=False,
    ).to(device)
    # The VLM loads in bfloat16 and the action expert in float32. On CPU run it
    # all in float32 (no mixed-dtype attention, and fp32 is fast on CPUs); on
    # CUDA keep bf16 weights and wrap calls in autocast(device).
    if device.type == "cpu":
        policy = policy.float()
    policy.eval()
    return policy, {k: v.to(device) for k, v in stats.items()}


def obs_to_batch(obs: dict, stats: dict, device: torch.device) -> dict:
    from smolvla.normalize import normalize_state

    state = torch.from_numpy(obs["state"]).unsqueeze(0).to(device)
    batch = {"observation.state": normalize_state(state, stats)}
    for key, cam in zip(IMAGE_KEYS, CAMERAS):
        img = torch.from_numpy(obs["images"][cam]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        batch[key] = img.to(device)
    return batch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="lerobot/smolvla_base")
    p.add_argument("--stats-from", type=Path, help="Dataset parquet to compute normalization stats from")
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=200, help="Control steps (30 Hz) per episode")
    p.add_argument("--exec-steps", type=int, default=10, help="Actions executed per predicted chunk")
    p.add_argument("--flow-steps", type=int, default=10, help="Flow-matching denoising steps")
    p.add_argument("--seed", type=int, default=1000, help="First episode seed (recording uses 0+)")
    p.add_argument("--video-dir", type=Path, default=Path("data/policy_runs"))
    p.add_argument("--threads", type=int, default=0, help="Torch CPU threads (0 = default)")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    print(f"loading {args.checkpoint} on {device} ({torch.get_num_threads()} CPU threads) ...")
    t0 = time.time()
    policy, stats = load_policy(args.checkpoint, args.stats_from, device)
    policy.config.num_steps = args.flow_steps
    print(f"loaded in {time.time() - t0:.0f}s")

    from smolvla.normalize import unnormalize_action

    tokens, mask = policy.tokenize_task(args.task, device=device)
    env = ElRobotSim()
    args.video_dir.mkdir(parents=True, exist_ok=True)
    successes = 0
    for ep in range(args.episodes):
        obs = env.reset(seed=args.seed + ep)
        frames, infer_times, queue = [], [], []
        for step in range(args.max_steps):
            if not queue:
                batch = obs_to_batch(obs, stats, device)
                batch["observation.language.tokens"] = tokens
                batch["observation.language.attention_mask"] = mask
                t = time.time()
                with autocast(device):
                    chunk = policy.predict_action_chunk(batch)[0].float()  # (50, 8) normalized
                infer_times.append(time.time() - t)
                goals = unnormalize_action(chunk, stats).clamp(0, 1).cpu().numpy()
                queue = list(goals[: args.exec_steps])
                print(f"  ep {ep} step {step:3d}: chunk in {infer_times[-1]:.2f}s  "
                      f"first goal {np.round(queue[0], 2)}")
            obs = env.step(queue.pop(0))
            frames.append(np.concatenate([obs["images"][c] for c in CAMERAS], axis=1))
            if env.is_success():
                break
        ok = env.is_success()
        successes += ok
        video = args.video_dir / f"episode_{ep:03d}.mp4"
        imageio.mimsave(str(video), frames, fps=int(env.control_hz))
        print(f"episode {ep}: success={ok}  cube z={env.cube_pos()[2]:.3f}  steps={step + 1}  "
              f"mean chunk time {np.mean(infer_times):.2f}s  video {video}")
    print(f"\nsuccess {successes}/{args.episodes}")


if __name__ == "__main__":
    main()
