"""Mobile manipulation mission: plan a path around obstacles, walk with the learned locomotion policy, switch to standing
balance at the work station, then run the perception-driven pick-and-place task graph."""
from __future__ import annotations
import numpy as np
import mujoco
from ..control.balance import StandingBalancer
from ..nav.planner import astar, PathFollower, approach
from ..memory.spatial import SpatialMemory


class MissionLog(list):
    def add(self, t, kind, detail=""): self.append((round(float(t), 2), kind, detail))


def make_map(mem: SpatialMemory, sim, static_names, inflate=0.3):
    """Occupancy grid from collision geometry of static bodies (not from visual splats)."""
    m, d = sim.m, sim.d
    for n in static_names:
        b = m.body(n)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b.id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                mem.mark_box(d.geom_xpos[g], m.geom_size[g], inflate)


def walk_to(sim, walker, goal_xy, goal_yaw, mem, log, max_time=40.0, obstacles_cb=None, vmax=0.8, wmax=0.8, pos_tol=0.2, yaw_tol=0.1, follower_kw=None):
    """Closed-loop navigation. Replans if the path is blocked (obstacle appears) and aborts safely on falls/timeouts."""
    follower = PathFollower(vmax=vmax, wmax=wmax, **(follower_kw or {}))
    pos, yaw = walker.pose(); path = astar(mem.grid, mem.grid_res, mem.grid_origin, pos, goal_xy)
    if path is None: log.add(sim.time, "nav_fail", "no path"); return False
    log.add(sim.time, "path", f"{len(path)} waypoints"); t0 = sim.time; replans = 0
    while sim.time - t0 < max_time:
        pos, yaw = walker.pose()
        if walker.fallen: log.add(sim.time, "fall", "pelvis too low"); return False
        dist = np.linalg.norm(goal_xy - pos)
        err = (goal_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
        if dist < pos_tol and abs(err) < yaw_tol:             # arrived: come to a stop, then check he is still there
            for _ in range(50): walker.step(np.zeros(3))
            pos, yaw = walker.pose(); dist = np.linalg.norm(goal_xy - pos); err = (goal_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
            if walker.fallen: log.add(sim.time, "fall", "while stopping"); return False
            if dist < 1.3 * pos_tol and abs(err) < 1.3 * yaw_tol: log.add(sim.time, "arrived", f"pos err {dist:.2f} m yaw err {err:.2f}"); return True
            continue
        if dist < 0.5: walker.step(approach(pos, yaw, goal_xy, goal_yaw, pos_tol, yaw_tol)); continue

        if obstacles_cb is not None and obstacles_cb():       # map changed: the planned path may now be blocked
            new = astar(mem.grid, mem.grid_res, mem.grid_origin, pos, goal_xy)
            if new is None: log.add(sim.time, "nav_blocked", "no alternative route"); return False
            path = new; replans += 1; log.add(sim.time, "replan", f"obstacle -> {len(path)} waypoints")
        cmd, _ = follower.command(pos, yaw, path); walker.step(cmd)
        if int((sim.time - t0) * 50) % 250 == 0: log.add(sim.time, 'nav_trace', f'pos {np.round(pos, 2).tolist()} yaw {yaw:.2f} cmd {np.round(cmd, 2).tolist()} goal_dist {np.linalg.norm(goal_xy - pos):.2f}')
    log.add(sim.time, "nav_timeout", ""); return False


def settle_standing(sim, walker, secs=2.0):
    """Hand over from the walking policy to the model-based standing controller."""
    walker.cmd[:] = 0
    walker.release(hook=getattr(walker, "frame", None))
    sim.balancer = StandingBalancer(sim); sim.balancer.prev = None; sim.balancer.capture()
    sim.step(int(secs / sim.m.opt.timestep))


def servo_to_pick_pose(sim, walker, perc, mem, log, label="blue_bottle", reach=(0.40, -0.12), tol=0.06, attempts=3):
    """Visual servoing of the base: stand where the arm's validated reach envelope covers the perceived object."""
    for k in range(attempts):
        dets = [d for d in perc.detect()[0] if d.label == label]
        if not dets: log.add(sim.time, "servo_no_detection", ""); return False
        obj = dets[0].centroid_world[:2]; goal = obj - np.array(reach)
        pos, _ = walker.pose(); err = np.linalg.norm(goal - pos)
        log.add(sim.time, "servo", f"attempt {k} base-to-pose error {err:.2f} m")
        if err < tol: return True
        if not walk_to(sim, walker, goal, 0.0, mem, log, max_time=20, pos_tol=tol, yaw_tol=0.1): pass
    pos, _ = walker.pose(); return bool(np.linalg.norm(goal - pos) < 2 * tol)
