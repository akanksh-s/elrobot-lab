"""Fine-tune SmolVLA on ElRobot episodes, CPU or CUDA (adapted from norma-core smolvla_py/scripts/train.py).

    .venv/bin/python train_sim.py --parquets data/sim_pick.parquet --steps 200 --batch-size 2

Works for sim episodes and for real recordings exported with
dataset-generator (same parquet format). Differences from norma-core's
train.py: also runs on CPU (all float32; that script requires CUDA), uses
ElRobot's 8 joints instead of the SO-101's 6. On CUDA it uses bf16 autocast
like the original. CPU training is slow (seconds per step), so treat it as a
pipeline check or a small overnight run; real fine-tunes want an NVIDIA GPU
(norma-core's train.py / nebius.md) and use the same parquet files.
"""

from __future__ import annotations

import argparse
import math
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from smolvla import SmolVLAPolicy
from smolvla.dataset import PickAndPlaceDataset, collate_samples
from smolvla.normalize import normalize_action, normalize_state
from smolvla.stats import compute_stats, save_stats

from run_policy_sim import IMAGE_KEYS, N_JOINTS, autocast, pick_device


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parquets", type=Path, nargs="+", default=[Path("data/sim_pick.parquet")])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base-checkpoint", default="lerobot/smolvla_base")
    p.add_argument("--output", type=Path, default=Path("checkpoints/sim_run"))
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    ds = PickAndPlaceDataset(args.parquets, image_keys=IMAGE_KEYS)
    print(f"episodes: {ds.total_episodes}  frames: {len(ds)}  joints: {ds.n_joints}")
    if ds.n_joints != N_JOINTS:
        raise SystemExit(f"expected {N_JOINTS} joints, dataset has {ds.n_joints}")

    args.output.mkdir(parents=True, exist_ok=True)
    stats = compute_stats(ds._state, ds._action)
    stats_path = args.output / "stats.safetensors"
    save_stats(stats, stats_path)

    print(f"loading {args.base_checkpoint} ...")
    policy = SmolVLAPolicy.from_pretrained(
        args.base_checkpoint,
        config_overrides={"image_keys": list(IMAGE_KEYS), "state_dim": N_JOINTS,
                          "action_dim": N_JOINTS, "load_vlm_weights": False, "empty_cameras": 0},
        strict=False,
    ).to(device)
    if device.type == "cpu":
        policy = policy.float()  # CPU: all float32. CUDA: bf16 VLM + autocast.
    policy.train()
    trainable = [p for p in policy.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in policy.parameters())
    print(f"trainable params: {n_train:,} / {n_total:,} ({100 * n_train / n_total:.1f}%)")

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-10,
                            fused=device.type == "cuda")

    def lr_at(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        s = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers,
                        collate_fn=partial(collate_samples, image_keys=IMAGE_KEYS))

    step, t0, running = 0, time.time(), []
    while step < args.steps:
        for raw in loader:
            if step >= args.steps:
                break
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in raw.items()}
            batch["observation.state"] = normalize_state(batch["observation.state"], stats)
            batch["action"] = normalize_action(batch["action"], stats)
            tokens, mask = policy.tokenize_task(batch.pop("task"), device=device)
            batch["observation.language.tokens"] = tokens
            batch["observation.language.attention_mask"] = mask

            with autocast(device):
                loss, info = policy.forward(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            opt.step()
            sched.step()
            running.append(info["loss"])
            step += 1
            if step % args.log_every == 0:
                dt = time.time() - t0
                print(f"step {step:>5}/{args.steps}  loss {sum(running) / len(running):.4f}  "
                      f"lr {sched.get_last_lr()[0]:.2e}  {dt / step:.1f}s/step  "
                      f"eta {dt / step * (args.steps - step) / 60:.0f} min", flush=True)
                running = []
            if step % args.save_every == 0 or step == args.steps:
                out = args.output / ("final" if step == args.steps else f"step-{step:06d}")
                policy.save_pretrained(out)
                (out / "stats.safetensors").write_bytes(stats_path.read_bytes())
                print(f"  saved {out}")


if __name__ == "__main__":
    main()
