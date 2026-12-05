"""Build the ElRobot MuJoCo scene from the norma-core follower URDF.

Output: elrobot_scene.xml (robot + floor + cube + cameras + position actuators).
Re-run after changing anything here:  .venv/bin/python build_scene.py
"""

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
URDF = HERE.parent / "norma-core/hardware/elrobot/simulation/elrobot_follower.urdf"

ARM_JOINTS = [f"rev_motor_0{i}" for i in range(1, 8)]
GRIPPER_JOINT = "rev_motor_08"

# (body name, half size m, rgba, mass kg). "cube" is the pick-and-lift cube.
# For stacking: blue (largest) at the bottom, green on it, red on top.
CUBES = [
    ("cube", 0.015, [0.85, 0.20, 0.15, 1], 0.02),          # small, 3.0 cm, red
    ("cube_medium", 0.0175, [0.20, 0.65, 0.25, 1], 0.03),  # medium, 3.5 cm, green
    ("cube_large", 0.022, [0.20, 0.35, 0.85, 1], 0.05),    # large, 4.4 cm, blue
]

# Stand camera. World frame: robot base at the origin, the arm reaches along
# +Y, +Z is up. EDIT THESE to match where your real camera stand sits
# (metres), then re-run this script and re-record sim episodes.
STAND_CAMERA_POS = [0.25, 0.42, 0.30]      # ~1 ft tall stand, front-right of the workspace
STAND_CAMERA_TARGET = [0.0, 0.20, 0.02]    # point it looks at (middle of the cube area)
STAND_CAMERA_FOVY = 60                     # vertical field of view, degrees


def look_at(pos, target, up=(0.0, 0.0, 1.0)) -> list[float]:
    """MuJoCo camera xyaxes (right, up) for a camera at pos looking at target."""
    fwd = np.asarray(target, float) - np.asarray(pos, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    return [*right.tolist(), *cam_up.tolist()]


# URDF effort limit is 2.94 Nm for every joint (ST3215 30 kg servo).
KP, FORCE = 25.0, 2.94


def urdf_with_compiler_settings() -> Path:
    if not URDF.exists():
        raise SystemExit(f"{URDF} not found: clone norma-core next to this repo's sim/ folder "
                         "(see README).")
    assets = HERE / "assets"
    if not assets.is_dir() or not any(assets.glob("*.stl")):
        import shutil
        shutil.copytree(URDF.parent / "assets", assets, dirs_exist_ok=True)
    src = URDF.read_text()
    tag = (
        '<mujoco><compiler meshdir="assets" discardvisual="false" fusestatic="false" '
        'boundmass="0.001" boundinertia="1e-8" strippath="true"/></mujoco>'
    )
    src = src.replace('<robot name="Elrobot" >', '<robot name="Elrobot" >\n  ' + tag, 1)
    out = HERE / "elrobot_tmp.urdf"
    out.write_text(src)
    return out


def build() -> mujoco.MjSpec:
    robot = mujoco.MjSpec.from_file(str(urdf_with_compiler_settings()))
    spec = robot

    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480

    # Joint dynamics so position control is stable on light links.
    for j in spec.joints:
        if j.name in ARM_JOINTS + [GRIPPER_JOINT]:
            j.armature = 0.005
            j.damping = [0.2, 0, 0]
            j.frictionloss = 0.01
        elif j.name.startswith("rev_motor_08_"):
            j.armature = 0.001
            j.damping = [1.0, 0, 0]

    # Grippy collision geoms (the URDF collision meshes are convex-hulled by MuJoCo).
    # Collision bits: robot = 2, environment = 1. Robot geoms collide with the
    # environment (conaffinity 1) but not with each other, because convex hulls
    # of neighbouring links overlap at the joints.
    for g in spec.geoms:
        if g.contype or g.conaffinity:
            g.friction = [1.5, 0.02, 0.001]
            g.condim = 4
            g.contype = 2
            g.conaffinity = 1

    # Position servos, ctrl in radians (same units as the URDF joint limits).
    for name in ARM_JOINTS + [GRIPPER_JOINT]:
        j = spec.joint(name)
        a = spec.add_actuator(name=name.replace("rev_", ""), target=name)
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.set_to_position(kp=KP if name != GRIPPER_JOINT else 6.0)
        a.ctrlrange = list(j.range)
        a.ctrllimited = True
        a.forcerange = [-FORCE, FORCE]
        a.forcelimited = True

    world = spec.worldbody
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.82, 0.82, 0.80], rgb2=[0.74, 0.74, 0.72], width=300, height=300)
    spec.add_material(name="floor", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.05)
    world.add_light(pos=[0, 0.2, 1.2], dir=[0, 0, -1], diffuse=[0.55, 0.55, 0.55], castshadow=True)
    world.add_light(pos=[0.6, -0.4, 0.8], dir=[-0.5, 0.4, -0.7], diffuse=[0.4, 0.4, 0.4])
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.headlight.ambient = [0.15, 0.15, 0.15]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05],
                   material="floor", friction=[1.0, 0.02, 0.001], contype=1, conaffinity=3)

    # Cubes in front of the arm (it reaches along +Y). Each has a free joint
    # "<name>_free". All fit the gripper's 5 cm opening.
    for (name, half, rgba, mass), x in zip(CUBES, [0.0, -0.06, 0.06]):
        body = world.add_body(name=name, pos=[x, 0.22, half])
        body.add_freejoint(name=f"{name}_free")
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[half] * 3, rgba=rgba,
                      mass=mass, friction=[1.5, 0.02, 0.001], condim=4, contype=1, conaffinity=3)

    # Policy cameras, matching the real setup: a camera on the NormaCore stand
    # (~1 ft tall) looking at the workspace, and one on the gripper ("wrist").
    sx, sy, sz = STAND_CAMERA_POS
    stand = world.add_body(name="camera_stand", pos=[sx, sy, 0.0])
    stand.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.008, sz / 2, 0], pos=[0, 0, sz / 2],
                   rgba=[0.25, 0.25, 0.25, 1], contype=0, conaffinity=0)
    stand.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.05, 0.004, 0], pos=[0, 0, 0.004],
                   rgba=[0.25, 0.25, 0.25, 1], contype=0, conaffinity=0)
    world.add_camera(name="stand", pos=STAND_CAMERA_POS,
                     xyaxes=look_at(STAND_CAMERA_POS, STAND_CAMERA_TARGET), fovy=STAND_CAMERA_FOVY)
    # Debug views (not used by the policy).
    world.add_camera(name="top", pos=[0.0, 0.2, 0.75], xyaxes=[1, 0, 0, 0, 1, 0], fovy=50)
    world.add_camera(name="side", pos=[0.55, 0.15, 0.3], xyaxes=[0, 1, 0, -0.45, 0, 0.9], fovy=55)
    spec.body("Gripper_Base_v1_1").add_camera(
        name="wrist", pos=[0.0, -0.03, 0.09], xyaxes=[1, 0, 0, 0, 0.77, 0.64], fovy=70)

    cube_qpos = []
    for (name, half, _, _), x in zip(CUBES, [0.0, -0.06, 0.06]):
        cube_qpos += [x, 0.22, half, 1, 0, 0, 0]
    spec.add_key(name="home", qpos=[0.0] * 10 + cube_qpos, ctrl=[0.0] * 8)
    add_finger_pads(spec)
    return spec


# Fingertip pads, in world coordinates at the zero pose (measured from the jaw
# meshes): fingers span y 0.325..0.363 and z 0.203..0.234. Inner faces sit at
# x=+0.0297 (jaw 01) and x=-0.0206 (jaw 02) when open (motor 8 = 0 rad).
PAD_HALF = [0.0025, 0.019, 0.0155]
PADS = {"Gripper_Jaw_01_v1_1": [0.0322, 0.344, 0.2185],
        "Gripper_Jaw_02_v1_1": [-0.0231, 0.344, 0.2185]}
GRASP_POINT = [0.0045, 0.345, 0.2185]  # midway between the fingertips


def add_finger_pads(spec: mujoco.MjSpec) -> None:
    """Replace the jaws' L-shaped convex hulls with thin box pads at the fingertips.

    MuJoCo collides meshes as convex hulls; each jaw hull spans the gap between
    the fingers, so nothing could ever sit between them.
    """
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    def to_local(body_name, world_pos):
        b = data.body(body_name)
        rot = b.xmat.reshape(3, 3)
        pos = rot.T @ (np.asarray(world_pos) - b.xpos)
        quat = np.zeros(4)
        mujoco.mju_negQuat(quat, b.xquat)  # undo body rotation: pad axes = world axes
        return pos.tolist(), quat.tolist()

    for g in spec.geoms:
        parent = g.parent.name if g.parent is not None else ""
        if parent in PADS or parent == "Gripper_Gear_v1_1":
            if g.contype:
                g.contype = 0
                g.conaffinity = 0
    for body_name, world_pos in PADS.items():
        pos, quat = to_local(body_name, world_pos)
        spec.body(body_name).add_geom(
            name=f"pad_{body_name[-7:-5]}", type=mujoco.mjtGeom.mjGEOM_BOX, size=PAD_HALF,
            pos=pos, quat=quat, rgba=[0.15, 0.15, 0.15, 1], contype=2, conaffinity=1,
            friction=[2.0, 0.05, 0.001], condim=4, density=0, solref=[0.01, 1], margin=0.0005)
    pos, _ = to_local("Gripper_Base_v1_1", GRASP_POINT)
    spec.body("Gripper_Base_v1_1").add_site(name="grasp", pos=pos, size=[0.004, 0, 0],
                                            rgba=[0, 1, 0, 0])  # invisible: keep it out of camera images


if __name__ == "__main__":
    spec = build()
    model = spec.compile()
    out = HERE / "elrobot_scene.xml"
    out.write_text(spec.to_xml())
    print(f"wrote {out}: nq={model.nq} nu={model.nu} ncam={model.ncam} neq={model.neq}")
