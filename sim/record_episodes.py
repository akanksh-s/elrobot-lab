"""Record scripted pick-and-lift episodes in the norma-core SmolVLA parquet format.

    .venv/bin/python record_episodes.py --episodes 50 --out data/sim_pick.parquet

Each episode: random cube position and rotation, then an IK-scripted expert
moves above the cube, descends, closes the gripper and lifts. Frames are
recorded at 30 Hz with two 224x224 cameras (stand, wrist). Only successful
episodes are kept unless --keep-failures is given.

Parquet schema (same as norma-core/software/ai/smolvla_py/smolvla/dataset.py):
    episode_start_ns, timestamp_ns_since_episode_start  uint64
    joints  list<struct{position_norm: f32, goal_norm: f32}>   (8 joints)
    images  list<struct{jpeg: binary}>                          (stand, wrist)
    task    string
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from elrobot_env import CAMERAS, DEFAULT_TASK, ElRobotSim

GRIPPER_CLOSED = 0.73  # normalized motor-8 goal (~1.6 rad) that squeezes a 3 cm cube
PREGRASP_Z, GRASP_Z, LIFT_Z = 0.08, 0.03, 0.09


def jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def expert_plan(env: ElRobotSim, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Joint-space segments (start_goal, end_goal, n_ticks) for one pick-and-lift."""
    c = env.cube_pos()
    yaw = env.cube_yaw() + np.pi / 2  # close across the cube's faces
    qg, eg = env.solve_ik([c[0], c[1], GRASP_Z], yaw)
    qp, ep = env.solve_ik([c[0], c[1], PREGRASP_Z], yaw, q_init=qg)
    ql, el = env.solve_ik([c[0], c[1], LIFT_Z], yaw, q_init=qg)
    if max(eg, ep, el) > 0.003:
        raise RuntimeError(f"IK failed (errors {eg:.4f}, {ep:.4f}, {el:.4f})")

    def g(q_arm, grip):
        return np.concatenate([env.to_norm(np.r_[q_arm, 0.0])[:7], [grip]]).astype(np.float32)

    # Slight timing jitter so episodes are not all identical in speed.
    j = lambda n: int(n * rng.uniform(0.85, 1.15))
    start = env.goal_norm()
    return [
        (start, g(qp, 0.0), j(60)),                     # move above the cube, gripper open
        (g(qp, 0.0), g(qg, 0.0), j(36)),                # descend
        (g(qg, 0.0), g(qg, GRIPPER_CLOSED), j(24)),     # close
        (g(qg, GRIPPER_CLOSED), g(ql, GRIPPER_CLOSED), j(36)),  # lift
        (g(ql, GRIPPER_CLOSED), g(ql, GRIPPER_CLOSED), 15),     # hold
    ]


def record_episode(env: ElRobotSim, seed: int, task: str, preview: list | None = None):
    rng = np.random.default_rng(seed + 10_000)
    obs = env.reset(seed=seed)
    rows = []
    episode_start_ns = time.time_ns()
    tick_ns = int(1e9 / env.control_hz)
    t = 0
    for a, b, n in expert_plan(env, rng):
        for i in range(n):
            s = (i + 1) / n
            s = s * s * (3 - 2 * s)  # smoothstep
            goal = a + (b - a) * s
            rows.append({
                "episode_start_ns": episode_start_ns,
                "timestamp_ns_since_episode_start": t * tick_ns,
                "joints": [{"position_norm": float(p), "goal_norm": float(q)}
                           for p, q in zip(obs["state"], goal)],
                "images": [{"jpeg": jpeg(obs["images"][cam])} for cam in CAMERAS],
                "task": task,
            })
            if preview is not None:
                preview.append(np.concatenate([obs["images"][c] for c in CAMERAS], axis=1))
            obs = env.step(goal)
            t += 1
    return rows, env.is_success()


SCHEMA = pa.schema([
    ("episode_start_ns", pa.uint64()),
    ("timestamp_ns_since_episode_start", pa.uint64()),
    ("joints", pa.list_(pa.struct([("position_norm", pa.float32()), ("goal_norm", pa.float32())]))),
    ("images", pa.list_(pa.struct([("jpeg", pa.binary())]))),
    ("task", pa.string()),
])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("data/sim_pick.parquet"))
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-failures", action="store_true")
    p.add_argument("--preview", default="data/preview_episode0.mp4",
                   help="MP4 of the first episode (stand | wrist). Empty string to skip.")
    args = p.parse_args()

    env = ElRobotSim()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = pq.ParquetWriter(str(args.out), SCHEMA, compression="zstd")
    kept = failed = frames = 0
    t0 = time.time()
    seed = args.seed
    while kept < args.episodes:
        preview = [] if (kept == 0 and args.preview) else None
        try:
            rows, ok = record_episode(env, seed, args.task, preview)
        except RuntimeError as e:
            print(f"seed {seed}: skipped ({e})")
            seed += 1
            continue
        seed += 1
        if not ok and not args.keep_failures:
            failed += 1
            print(f"seed {seed - 1}: cube not lifted, discarded")
            continue
        writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
        kept += 1
        frames += len(rows)
        if preview:
            Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(args.preview, preview, fps=int(env.control_hz))
        print(f"episode {kept}/{args.episodes}: {len(rows)} frames, success={ok}")
    writer.close()
    print(f"\nwrote {args.out}: {kept} episodes, {frames} frames, {failed} discarded, "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
