"""Isolated test: can the left hand pinch the white plate (standing in its rack) by its side edge and lift it?"""
import sys, numpy as np, mujoco
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm

THUMB_PINCH = np.array([0.0, 0.46, 0.75]); FING_PINCH = np.array([-0.8, -1.2, -0.8, -1.2])
def hand_to(arm, thumb, fing, secs=1.0):
    g0 = arm.s.target[arm.hand].copy(); tgt = np.concatenate([thumb, fing]); n = int(secs / (5 * arm.s.m.opt.timestep))
    for i in range(n):
        arm.s.target[arm.hand] = g0 + (tgt - g0) * (i + 1) / n; arm._tick()

def shot(s, path):
    import cv2
    r = mujoco.Renderer(s.m, 480, 640); cam = mujoco.MjvCamera(); cam.lookat[:] = s.body_pos('plate') + [0, 0.05, 0]; cam.distance = 0.55; cam.azimuth = 135; cam.elevation = -20
    r.update_scene(s.d, cam); a = r.render()[:, :, ::-1].copy(); cam.azimuth = 40; r.update_scene(s.d, cam); b = r.render()[:, :, ::-1].copy(); cv2.imwrite(path, np.hstack([a, b]))

def run(dy=0.10, dz=0.0, depth=0.02, thumb=THUMB_PINCH, fing=FING_PINCH, verbose=True):
    s = G1Sim(ENVIRONMENTS["kitchen_task2"]); s.reset(); s.m.opt.cone = 1; s.m.opt.impratio = 10.0
    qa = s.m.jnt_qposadr[s.m.joint('bottle_free').id]; s.d.qpos[qa:qa + 3] = [0.8, -0.45, 0.80]     # bottle out of the way for this test
    s.d.qpos[0], s.d.qpos[1] = 0.0, 0.30; mujoco.mj_forward(s.m, s.d); s.balancer = StandingBalancer(s); s.balancer.capture()
    arm = RightArm(s, SafetyMonitor(s), side="left", tempo=1.5, waist_weight=0.5); arm.ready()
    pl = s.body_pos("plate"); off = np.array([0.009, -0.031, 0.014])
    pinch = np.array([pl[0], pl[1] + 0.09 - depth, pl[2] + dz]); site = pinch - off
    hand_to(arm, np.zeros(3), np.zeros(4), 1.0)                                           # open
    arm.cart([[site[0], site[1] + 0.13, site[2] + 0.02], [site[0], site[1] + 0.13, site[2]]], 0.1)       # hover beside the plate
    arm.cart([site], 0.04); s.step(60)                                                    # slide in along the plate's plane
    if verbose and 'SHOT' in __import__('os').environ:
        shot(s, '/tmp/pin_before.png')
    hand_to(arm, thumb, fing, 1.5); s.step(60)
    if verbose and 'SHOT' in __import__('os').environ: shot(s, '/tmp/pin_after.png'); print('site err', (s.site_pos('left_grasp') - site).round(3), 'tips', {n: s.body_pos(n).round(3) for n in ('left_hand_thumb_2_link','left_hand_index_1_link','left_hand_middle_1_link')})
    tot = 0.0; con = {}
    for b in ("plate",):
        tot, con = arm.hand_contacts(b)
    z0 = s.body_pos("plate")[2]
    arm.cart([[site[0], site[1], site[2] + 0.08]], 0.05); s.step(120)
    s.step(300); z1 = s.body_pos("plate")[2]; tot2, con2 = arm.hand_contacts("plate")
    up = s.d.xmat[s.m.body("plate").id].reshape(3, 3)[:, 2]
    if verbose: print(f"dy {dy} dz {dz} depth {depth}: contact {tot:.1f} N {list(con)} -> lift dz {z1 - z0:.3f}  after {tot2:.1f} N {list(con2)}  plate axis {up.round(2)} pos {s.body_pos('plate').round(3)}")
    return z1 - z0, tot2

if __name__ == "__main__":
    for depth in (0.03, 0.04):
        for dz in (0.0, 0.02):
            run(depth=depth, dz=dz)
