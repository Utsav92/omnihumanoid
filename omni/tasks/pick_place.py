from __future__ import annotations
import numpy as np
from .graph import TaskNode, TaskRunner
from ..skills.manipulation import SkillResult, RightArm, SEED


def build_pick_place(sim, arm: RightArm, perception, obj="bottle", label="blue_bottle", goal="plate",
                     use_recovery=True, on_event=None, agent=None):
    """Retrieve `obj` and place it on `goal`. Positions come from perception, never from simulator ground truth,
    except for the *success check*, which uses the simulator to evaluate (the robot does not see it)."""
    state = dict(target=None)

    def observe(res=None):
        dets, _, _ = perception.detect()
        c = [d for d in dets if d.label == label]
        if not c:
            return SkillResult(False, "object not found")
        d = max(c, key=lambda d: d.pixels)
        state["target"] = d.centroid_world
        return SkillResult(True, "located", dict(pos=d.centroid_world, conf=d.confidence))

    def retreat_and_reobserve(res):
        # clear the arm from the view and workspace, then look again
        p = sim.site_pos("right_grasp")
        arm.cart([[p[0] - 0.05, p[1] - 0.10, 0.95]], 0.1); arm.set_hand(np.array([0, 0.72, -1.74]), 0.0, 0.8)
        observe()

    def do_pick():
        if state["target"] is None:
            return SkillResult(False, "object not found")
        off = None if agent is None else agent.offset
        r = arm.pick(obj, state["target"], offset=off)
        if agent is not None and r.ok: agent.mark_resolved(True)
        return r

    def regrasp(res):
        # release anything held, drop back to the ready pose and re-localise (object may have moved)
        arm.set_hand(np.array([0, 0.72, -1.74]), 0.0, 0.8)
        p = sim.site_pos("right_grasp")
        arm.cart([[p[0], p[1] - 0.12, 0.95]], 0.1)
        observe()

    def do_place():
        g = sim.body_pos(goal)  # destination table is known from the (static) scene map
        return arm.place(obj, g[:2], g[2] + 0.005)

    def placed():
        o, g = sim.body_pos(obj), sim.body_pos(goal)
        return bool(np.linalg.norm(o[:2] - g[:2]) < 0.09 and abs(o[2] - (g[2] + 0.085)) < 0.03)

    def _provider():
        return state["target"] if observe().ok else None

    def agent_recover(res):
        agent.recover(res, _provider)
    rec = ([("*", agent_recover)] if agent is not None else [("*", regrasp)]) if use_recovery else []
    nodes = [
        TaskNode("ready", arm.ready, timeout=20, max_retries=0),
        TaskNode("locate", observe, recovery=[("not found", lambda r: None)] if use_recovery else [], max_retries=1),
        TaskNode("pick", do_pick, precondition=lambda: state["target"] is not None, recovery=rec, timeout=40,
                 max_retries=2 if use_recovery else 0),
        TaskNode("place", do_place, success=placed, timeout=30, max_retries=0),
    ]
    return TaskRunner(sim, nodes), state
