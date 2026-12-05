#!/usr/bin/env python3
"""Run a fine-tuned SmolVLA policy on the real ElRobot follower, smoothly.

DRY RUN BY DEFAULT: predicts and prints, sends nothing. Add --execute to move the arm.

    cd ~/Projects/Elrobot/sim
    .venv/bin/python ../hardware/run_policy_safe.py \
        --checkpoint checkpoints/real_run/final --bus-serial <FOLLOWER_SERIAL> \
        --task "pick up the red cube"              # dry run
    ... --execute                                  # move the arm

Why the follower jerks with norma-core's run_policy.py, and what this does instead:

  norma-core run_policy.py                 this script
  ---------------------------------------  ----------------------------------------------
  sends one goal per prediction, then      streams the first --exec-steps goals of each
  waits ~1.7 s (CPU) for the next one      50-step chunk at --hz (the 10 Hz rate the data
  -> rush, freeze, rush                    was recorded at)
  servo speed/acceleration left at max     sets Goal Speed and Acceleration registers
                                           before moving (as the teleop example does)
  only aborts on a big jump                also clamps every step to --max-step-ticks, so
                                           a bad prediction slows down, not snaps
  torque state untouched                   before torque-on, goal := present position (no
                                           jump to a stale goal); on exit, holds position
                                           (or --release-on-exit goes limp)
  6 motors (SO-101) by default             8 motors (ElRobot), checked against the model

Untested on hardware yet. Start with the dry run, then --execute with a hand
on the power switch and the arm in a clear space.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_REPO = ROOT / "norma-core"
sys.path.insert(0, str(ROOT / "sim"))

QUEUE_ID = "inference/normvla"
REG_TORQUE_ENABLE = 0x28
REG_ACC = 0x29
REG_GOAL_POSITION = 0x2A
REG_GOAL_SPEED = 0x2E


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Fine-tuned checkpoint dir (with stats.safetensors)")
    p.add_argument("--bus-serial", required=True, help="Follower bus serial (station web UI)")
    p.add_argument("--task", required=True)
    p.add_argument("--server", default="localhost")
    p.add_argument("--repo", default=str(DEFAULT_REPO), help="norma-core checkout")
    p.add_argument("--motor-ids", default="1,2,3,4,5,6,7,8")
    p.add_argument("--execute", action="store_true", help="Actually move the arm (default: dry run)")
    p.add_argument("--hz", type=float, default=10.0, help="Goal streaming rate; match the dataset frame rate")
    p.add_argument("--exec-steps", type=int, default=10, help="Goals executed per predicted chunk")
    p.add_argument("--max-step-ticks", type=int, default=25,
                   help="Max change per goal per step (25 ticks at 10 Hz ~ 22 deg/s)")
    p.add_argument("--max-start-delta", type=int, default=400,
                   help="Refuse a chunk whose first goal is this far (ticks) from the present position")
    p.add_argument("--goal-speed", type=int, default=800, help="Servo Goal Speed register (steps/s)")
    p.add_argument("--accel", type=int, default=20, help="Servo Acceleration register (0-254, lower = softer)")
    p.add_argument("--max-chunks", type=int, default=0, help="Stop after N chunks (0 = until Ctrl-C)")
    p.add_argument("--release-on-exit", action="store_true", help="Torque off on exit (arm goes limp!)")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def setup_imports(repo: str):
    repo = Path(repo).resolve()
    sys.path.insert(0, str(repo / "software" / "station" / "shared"))
    sys.path.insert(0, str(repo))
    global new_station_client, send_commands, normvla, st3215, commands, drivers
    from station_py import new_station_client, send_commands  # noqa: F401
    from target.gen_python.protobuf.drivers.inferences import normvla  # noqa: F401
    from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: F401
    from target.gen_python.protobuf.station import commands, drivers  # noqa: F401


def sync_write(bus: str, address: int, values: list[tuple[int, bytes]]):
    cmd = st3215.Command(
        target_bus_serial=bus,
        sync_write=st3215.ST3215SyncWriteCommand(
            address=address,
            motors=[st3215.ST3215SyncWriteCommand_MotorWrite(motor_id=m, value=v) for m, v in values],
        ),
    )
    return commands.DriverCommand(type=drivers.StationCommandType.STC_ST3215_COMMAND, body=cmd.encode())


def u16(v: int) -> bytes:
    return int(v).to_bytes(2, "little")


async def fetch_frame(client, last_id: bytes, timeout: float = 5.0):
    """Newest inference/normvla frame whose id differs from last_id."""
    deadline = time.time() + timeout
    while True:
        qr = client.read_from_tail(QUEUE_ID, offset=b"\x00", limit=1, step=1, buf_size=1)
        entry = await asyncio.wait_for(qr.data.get(), timeout=timeout)
        if entry is None:
            raise RuntimeError(f"{QUEUE_ID} delivered no frame ({qr.err}). Is the follower's "
                               "torque on, or st3215-bus set to the follower in station.yaml?")
        frame = normvla.FrameReader(memoryview(bytes(entry.Data)))
        fid = bytes(frame.get_global_frame_id())
        if fid != last_id:
            return frame, fid
        if time.time() > deadline:
            raise RuntimeError(f"no new {QUEUE_ID} frame for {timeout}s")
        await asyncio.sleep(0.02)


def frame_to_batch(frame, stats, image_keys, device):
    from smolvla.normalize import normalize_state
    joints = frame.get_joints() or []
    images = frame.get_images() or []
    if len(images) < len(image_keys):
        raise RuntimeError(f"frame has {len(images)} images, policy expects {len(image_keys)}")
    state = torch.tensor([[j.get_position_norm() for j in joints]], dtype=torch.float32, device=device)
    batch = {"observation.state": normalize_state(state, stats)}
    for i, key in enumerate(image_keys):
        with Image.open(io.BytesIO(bytes(images[i].get_jpeg()))) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        batch[key] = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    present = np.array([j.get_position() for j in joints], dtype=np.int64)
    ranges = np.array([(j.get_range_min(), j.get_range_max()) for j in joints], dtype=np.int64)
    return batch, present, ranges


async def main_async():
    args = parse_args()
    setup_imports(args.repo)
    from run_policy_sim import IMAGE_KEYS, autocast, load_policy, pick_device
    from smolvla.normalize import unnormalize_action

    logging.basicConfig(level=logging.WARNING)
    motor_ids = [int(x) for x in args.motor_ids.split(",")]
    device = pick_device(args.device)
    print(f"loading {args.checkpoint} on {device} ...")
    policy, stats = load_policy(args.checkpoint, None, device)
    tokens, mask = policy.tokenize_task(args.task, device=device)
    if policy.config.action_dim != len(motor_ids):
        raise SystemExit(f"model has {policy.config.action_dim} joints, --motor-ids has {len(motor_ids)}")

    client = await new_station_client(args.server, logging.getLogger("run_policy_safe"))
    frame, last_id = await fetch_frame(client, b"")
    n = len(frame.get_joints() or [])
    if n != len(motor_ids):
        raise SystemExit(f"station frame has {n} joints, expected {len(motor_ids)}. "
                         f"Check station.yaml inference st3215-bus points at the follower.")

    mode = "EXECUTE (arm will move)" if args.execute else "DRY RUN (nothing sent)"
    print(f"mode: {mode} | task: {args.task!r} | {args.hz} Hz, {args.exec_steps} steps/chunk, "
          f"max {args.max_step_ticks} ticks/step, speed {args.goal_speed}, accel {args.accel}")

    _, present, _ = frame_to_batch(frame, stats, IMAGE_KEYS, device)
    last_cmd = present.copy()
    if args.execute:
        # Hold where we are, soften motion, then torque on: no jump to a stale goal.
        await send_commands(client, [
            sync_write(args.bus_serial, REG_GOAL_POSITION, [(m, u16(p)) for m, p in zip(motor_ids, present)]),
            sync_write(args.bus_serial, REG_GOAL_SPEED, [(m, u16(args.goal_speed)) for m in motor_ids]),
            sync_write(args.bus_serial, REG_ACC, [(m, bytes([args.accel])) for m in motor_ids]),
            sync_write(args.bus_serial, REG_TORQUE_ENABLE, [(m, b"\x01") for m in motor_ids]),
        ])

    chunks = 0
    try:
        while not args.max_chunks or chunks < args.max_chunks:
            frame, last_id = await fetch_frame(client, last_id)
            batch, present, ranges = frame_to_batch(frame, stats, IMAGE_KEYS, device)
            batch["observation.language.tokens"] = tokens
            batch["observation.language.attention_mask"] = mask
            t = time.time()
            with autocast(device):
                chunk = policy.predict_action_chunk(batch)[0].float()
            goals_norm = unnormalize_action(chunk, stats).clamp(0, 1).cpu().numpy()
            lo, hi = ranges[:, 0], ranges[:, 1]
            goals_raw = np.round(lo + goals_norm * (hi - lo)).astype(np.int64)
            goals_raw = np.clip(goals_raw, np.minimum(lo, hi), np.maximum(lo, hi))
            chunks += 1

            start_delta = np.abs(goals_raw[0] - present)
            print(f"chunk {chunks}: predicted in {time.time() - t:.2f}s, first-goal |delta| per joint "
                  f"{start_delta.tolist()} (max {start_delta.max()})")
            if start_delta.max() > args.max_start_delta:
                print(f"  refused: a joint would move {start_delta.max()} > {args.max_start_delta} ticks. "
                      "Wrong model, wrong task text, or arm far from the training poses.")
                await asyncio.sleep(1.0)
                continue

            for g in goals_raw[: args.exec_steps]:
                tick = time.time()
                step = np.clip(g - last_cmd, -args.max_step_ticks, args.max_step_ticks)
                cmd = last_cmd + step
                if args.execute:
                    await send_commands(client, [sync_write(
                        args.bus_serial, REG_GOAL_POSITION, [(m, u16(v)) for m, v in zip(motor_ids, cmd)])])
                last_cmd = cmd
                await asyncio.sleep(max(0.0, 1.0 / args.hz - (time.time() - tick)))
            if not args.execute:
                print(f"  would send {args.exec_steps} goals ending at {last_cmd.tolist()}")
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nstopping.")
    finally:
        if args.execute:
            frame, _ = await fetch_frame(client, b"")
            _, present, _ = frame_to_batch(frame, stats, IMAGE_KEYS, device)
            cmds = [sync_write(args.bus_serial, REG_GOAL_POSITION, [(m, u16(p)) for m, p in zip(motor_ids, present)])]
            if args.release_on_exit:
                cmds.append(sync_write(args.bus_serial, REG_TORQUE_ENABLE, [(m, b"\x00") for m in motor_ids]))
            await send_commands(client, cmds)
            print("holding position" + (" then torque off" if args.release_on_exit else ""))


def main():
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
