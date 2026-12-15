"""Task graph: every node has preconditions, required skill, success/failure conditions, recovery actions, timeout."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class TaskNode:
    name: str
    skill: Callable[[], "object"]                      # returns SkillResult
    precondition: Callable[[], bool] = lambda: True
    success: Callable[[], bool] = lambda: True
    recovery: list = field(default_factory=list)       # list of (failure_substring, recovery_fn) tried in order
    timeout: float = 60.0                              # simulated seconds
    max_retries: int = 2


@dataclass
class Event:
    t: float
    kind: str      # step_start | step_ok | failure | recovery | abort | done
    node: str
    detail: str = ""


class TaskRunner:
    def __init__(self, sim, nodes, safety=None):
        self.s, self.nodes, self.safety = sim, nodes, safety
        self.events: list[Event] = []
        self.status = "idle"
        self.failures = 0
        self.recoveries = 0

    def log(self, kind, node, detail=""):
        self.events.append(Event(self.s.time, kind, node, detail))

    def run(self):
        from ..skills.manipulation import SafetyStop
        self.status = "running"
        for node in self.nodes:
            if not node.precondition():
                self.log("abort", node.name, "precondition failed"); self.status = "failed"; return False
            attempts = 0
            while True:
                self.log("step_start", node.name, f"attempt {attempts + 1}")
                t0 = self.s.time
                try:
                    res = node.skill()
                except SafetyStop as e:
                    self.log("abort", node.name, f"safety stop: {e}"); self.status = "safe_stop"; return False
                dur = self.s.time - t0
                ok = res.ok and node.success()
                if dur > node.timeout:
                    ok = False; res.reason = "timeout"
                if ok:
                    self.log("step_ok", node.name, res.reason); break
                self.failures += 1
                self.log("failure", node.name, res.reason)
                attempts += 1
                if attempts > node.max_retries:
                    self.log("abort", node.name, "retry limit reached"); self.status = "failed"; return False
                handled = False
                for key, fn in node.recovery:
                    if key in res.reason or key == "*":
                        try:
                            fn(res)
                        except SafetyStop as e:
                            self.log("abort", node.name, f"safety stop in recovery: {e}"); self.status = "safe_stop"; return False
                        self.recoveries += 1; handled = True
                        self.log("recovery", node.name, key); break
                if not handled:
                    self.log("abort", node.name, "no recovery available"); self.status = "failed"; return False
        self.status = "success"; self.log("done", "task", "success")
        return True
