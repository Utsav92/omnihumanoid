"""Scene construction: Unitree G1 (with hands) + environment, via MjSpec.

Robot description: MuJoCo Menagerie unitree_g1 (BSD-3-Clause, Unitree Robotics).
"""
from __future__ import annotations
import os
import mujoco

ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets")


def add_robot_sensors(spec: mujoco.MjSpec) -> None:
    """Head/wrist cameras, foot contact + wrist force/torque + fingertip touch sites."""
    torso = spec.body("torso_link")
    # head camera: G1 has no head link; Unitree's D435 sits on the torso front, looking forward.
    torso.add_camera(name="head_rgb", pos=[0.06, 0.0, 0.45], xyaxes=[0, -1, 0, 0.55, 0, 0.83], fovy=75)
    torso.add_camera(name="head_stereo_l", pos=[0.06, 0.03, 0.45], xyaxes=[0, -1, 0, 0.35, 0, 0.94], fovy=75)
    torso.add_camera(name="head_stereo_r", pos=[0.06, -0.03, 0.45], xyaxes=[0, -1, 0, 0.35, 0, 0.94], fovy=75)
    for side in ("left", "right"):
        wrist = spec.body(f"{side}_wrist_yaw_link")
        wrist.add_camera(name=f"{side}_wrist_cam", pos=[0.08, 0, 0.0],
                         xyaxes=[0, 1, 0, -1, 0, 0] if side == "left" else [0, -1, 0, 1, 0, 0], fovy=90)
        wrist.add_site(name=f"{side}_wrist_ft", pos=[0, 0, 0], size=[0.01] * 3)
        # grasp centre: palm-side point between fingers and thumb (palm faces +y local for right, -y for left)
        wrist.add_site(name=f"{side}_grasp", pos=[0.12, 0.04 if side == "right" else -0.04, 0], size=[0.01] * 3)
        spec.add_sensor(name=f"{side}_wrist_force", type=mujoco.mjtSensor.mjSENS_FORCE,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_wrist_ft")
        spec.add_sensor(name=f"{side}_wrist_torque", type=mujoco.mjtSensor.mjSENS_TORQUE,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_wrist_ft")
    for side in ("left", "right"):
        foot = spec.body(f"{side}_ankle_roll_link")
        foot.add_site(name=f"{side}_foot_site", pos=[0.04, 0, -0.02], size=[0.06, 0.03, 0.02],
                      type=mujoco.mjtGeom.mjGEOM_BOX)
        spec.add_sensor(name=f"{side}_foot_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_foot_site")


def add_floor_and_light(spec: mujoco.MjSpec) -> None:
    wb = spec.worldbody
    D = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    wb.add_light(pos=[1, 0, 3.5], dir=[0, 0, -1], type=D, diffuse=[0.8] * 3)
    wb.add_light(pos=[-2, 2, 3], dir=[0.5, -0.5, -1], type=D, diffuse=[0.4] * 3)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.62, 0.62, 0.60], rgb2=[0.56, 0.56, 0.54], width=256, height=256)
    mat = spec.add_material(name="floor_mat", texrepeat=[6, 6], texuniform=True, reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor_mat",
                friction=[1.0, 0.005, 0.0001])


def build_spec(env_builder=None, hands: bool = True) -> mujoco.MjSpec:
    xml = "g1_with_hands.xml" if hands else "g1.xml"
    spec = mujoco.MjSpec.from_file(os.path.join(ASSETS, xml))
    spec.compiler.degree = False
    add_robot_sensors(spec)
    add_floor_and_light(spec)
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    if env_builder is not None:
        env_builder(spec)
    return spec
