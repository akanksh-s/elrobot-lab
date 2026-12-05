"""ElRobot MuJoCo environment: cube pick-and-lift and three-cube stacking.

Observation / action conventions follow the norma-core SmolVLA dataset format:
  state  = 8 joint positions, normalized 0..1 over each joint's range
  action = 8 joint goals, normalized 0..1 the same way
  images = stand camera (~1 ft, cam0) + gripper camera (cam1), uint8 RGB

Joint order: rev_motor_01..07 (arm) then rev_motor_08 (gripper; 0 = open, 1 = closed).
Normalization here uses the URDF joint limits. The real robot normalizes over
the calibrated servo range instead; check each joint's direction and range
before moving a policy between sim and real.

Rendering uses EGL (Mesa radeonsi on AMD). Set MUJOCO_GL=egl before importing
mujoco; this module does that if it's unset.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SCENE = HERE / "elrobot_scene.xml"

ARM_JOINTS = [f"rev_motor_0{i}" for i in range(1, 8)]
GRIPPER_JOINT = "rev_motor_08"
JOINTS = ARM_JOINTS + [GRIPPER_JOINT]
CAMERAS = ("stand", "wrist")  # cam0 = stand camera, cam1 = gripper camera
DEFAULT_TASK = "pick up the red cube"
STACK_TASK = "stack the green cube on the blue cube, then the red cube on top"

# Cubes, smallest first; the scene defines their sizes (build_scene.CUBES).
CUBE_NAMES = ("cube", "cube_medium", "cube_large")
# Spawn region (metres) in front of the arm, which reaches along +Y.
CUBE_X = (-0.08, 0.08)
CUBE_Y = (0.16, 0.26)
LIFT_SUCCESS_Z = 0.06


class ElRobotSim:
    def __init__(self, image_size: int = 224, control_hz: float = 30.0,
                 cameras: tuple[str, ...] = CAMERAS, render: bool = True):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.cameras = cameras
        self.image_size = image_size
        self.control_hz = control_hz
        self.n_substeps = max(1, round(1.0 / (control_hz * self.model.opt.timestep)))
        self.renderer = mujoco.Renderer(self.model, image_size, image_size) if render else None

        m = self.model
        self.qpos_idx = np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS])
        self.lower = np.array([m.jnt_range[m.joint(j).id][0] for j in JOINTS])
        self.upper = np.array([m.jnt_range[m.joint(j).id][1] for j in JOINTS])
        self.act_idx = np.array([m.actuator(j.replace("rev_", "")).id for j in JOINTS])
        self.cube_qpos = {n: m.jnt_qposadr[m.joint(f"{n}_free").id] for n in CUBE_NAMES}
        self.cube_half = {n: float(m.geom(n).size[0]) for n in CUBE_NAMES}
        self.rng = np.random.default_rng()
        self._ik_data = mujoco.MjData(m)

    # ---- normalization -------------------------------------------------
    def to_norm(self, q: np.ndarray) -> np.ndarray:
        return (np.asarray(q) - self.lower) / (self.upper - self.lower)

    def from_norm(self, n: np.ndarray) -> np.ndarray:
        return self.lower + np.clip(n, 0.0, 1.0) * (self.upper - self.lower)

    # ---- episode control -----------------------------------------------
    def reset(self, seed: int | None = None, cube_xy: tuple[float, float] | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        placed: list[tuple[float, float, float]] = []  # (x, y, half)
        for name in CUBE_NAMES:
            half = self.cube_half[name]
            for _ in range(500):  # rejection-sample a spot clear of the other cubes
                if name == "cube" and cube_xy is not None:
                    xy = cube_xy
                else:
                    xy = (self.rng.uniform(*CUBE_X), self.rng.uniform(*CUBE_Y))
                if all(np.hypot(xy[0] - x, xy[1] - y) > 1.42 * (half + h) + 0.012
                       for x, y, h in placed):
                    break
            placed.append((xy[0], xy[1], half))
            yaw = self.rng.uniform(-np.pi / 4, np.pi / 4)
            q = self.cube_qpos[name]
            self.data.qpos[q:q + 3] = [xy[0], xy[1], half]
            self.data.qpos[q + 3:q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.ctrl[self.act_idx] = self.data.qpos[self.qpos_idx]
        for _ in range(100):  # let everything settle
            mujoco.mj_step(self.model, self.data)
        return self.observe()

    def step(self, goal_norm: np.ndarray) -> dict:
        self.data.ctrl[self.act_idx] = self.from_norm(goal_norm)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        return self.observe()

    def observe(self) -> dict:
        obs = {"state": self.to_norm(self.data.qpos[self.qpos_idx]).astype(np.float32)}
        if self.renderer is not None:
            obs["images"] = {}
            for cam in self.cameras:
                self.renderer.update_scene(self.data, camera=cam)
                obs["images"][cam] = self.renderer.render().copy()
        return obs

    def goal_norm(self) -> np.ndarray:
        """Currently commanded joint goals, normalized (the recorded 'action')."""
        return self.to_norm(self.data.ctrl[self.act_idx]).astype(np.float32)

    def cube_pos(self, name: str = "cube") -> np.ndarray:
        q = self.cube_qpos[name]
        return self.data.qpos[q:q + 3].copy()

    def cube_yaw(self, name: str = "cube") -> float:
        q = self.cube_qpos[name]
        w, x, y, z = self.data.qpos[q + 3:q + 7]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def is_success(self) -> bool:
        """Pick-and-lift task: the small red cube is lifted."""
        return bool(self.cube_pos()[2] > LIFT_SUCCESS_Z)

    def _resting_on(self, top: str, bottom: str) -> bool:
        pt, pb = self.cube_pos(top), self.cube_pos(bottom)
        dz = pt[2] - pb[2] - (self.cube_half[top] + self.cube_half[bottom])
        return abs(dz) < 0.006 and np.hypot(*(pt[:2] - pb[:2])) < self.cube_half[bottom]

    def stack_level(self) -> int:
        """Stacking task: 0 = nothing, 1 = green on blue, 2 = red on green on blue."""
        if not self._resting_on("cube_medium", "cube_large"):
            return 0
        return 2 if self._resting_on("cube", "cube_medium") else 1

    # ---- inverse kinematics (for the scripted expert) ------------------
    def solve_ik(self, target_pos, closing_yaw: float, q_init=None,
                 iters: int = 300, damping: float = 1e-3) -> tuple[np.ndarray, float]:
        """Arm joint angles putting the grasp point at target_pos, fingers pointing down.

        closing_yaw rotates the gripper about the vertical so the fingers close
        along that horizontal direction. Returns (q_arm[7], position error in m).
        """
        m, d = self.model, self._ik_data
        d.qpos[:] = self.data.qpos
        if q_init is not None:
            d.qpos[self.qpos_idx[:7]] = q_init
        arm_dofs = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        site = m.site("grasp").id
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        down = np.array([0.0, 0.0, -1.0])
        close_dir = np.array([np.cos(closing_yaw), np.sin(closing_yaw), 0.0])
        lo, hi = self.lower[:7], self.upper[:7]
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rot = d.site_xmat[site].reshape(3, 3)
            # Gripper frame: local +Y points along the fingers, local X is the closing axis.
            e_pos = np.asarray(target_pos) - d.site_xpos[site]
            e_rot = np.cross(rot[:, 1], down) + np.cross(rot[:, 0], close_dir)
            err = np.concatenate([e_pos, 0.3 * e_rot])
            if np.linalg.norm(e_pos) < 5e-4 and np.linalg.norm(e_rot) < 1e-2:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, site)
            jac = np.vstack([jacp[:, arm_dofs], 0.3 * jacr[:, arm_dofs]])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
            q = d.qpos[self.qpos_idx[:7]] + np.clip(dq, -0.2, 0.2)
            d.qpos[self.qpos_idx[:7]] = np.clip(q, lo, hi)
        mujoco.mj_kinematics(m, d)
        return d.qpos[self.qpos_idx[:7]].copy(), float(np.linalg.norm(target_pos - d.site_xpos[site]))
