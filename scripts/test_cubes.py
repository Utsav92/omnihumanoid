"""Pick one object from a standing pose with either arm and put it back down: checks the grasp works."""
import sys, numpy as np, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm, SafetyStop

for obj, side, dz in [(o, s, float(z)) for o, s in (("box_red", "right"), ("box_red2", "left"), ("box_green", "right")) for z in sys.argv[1:]]:
    s = G1Sim(ENVIRONMENTS["kitchen_task"]); s.reset()
    p = s.body_pos(obj)
    s.d.qpos[:2] = [0.0, p[1] + (0.13 if side == "right" else -0.13)]; mujoco.mj_forward(s.m, s.d)
    s.d.joint("bottle_free").qpos[:3] = [3, 3, 0.1]; mujoco.mj_forward(s.m, s.d)
    s.balancer = StandingBalancer(s); s.balancer.capture(); s.step(300)
    arm = RightArm(s, SafetyMonitor(s), side=side, tempo=2.0, waist_weight=0.5)
    try:
        arm.ready(); p = s.body_pos(obj)
        r = arm.pick(obj, p + [0, 0, dz], lift=0.12, target_force=15.0)
        print(obj, side, "dz", dz, r.ok, r.reason, {k: (round(float(v), 3) if np.isscalar(v) else v) for k, v in (r.data or {}).items() if k != "contacts"}, "z", round(float(s.body_pos(obj)[2]), 3))
    except SafetyStop as e: print(obj, side, "dz", dz, "safety", e)
