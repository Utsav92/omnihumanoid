"""Standing with the walking policy itself (zero velocity command) while the arms work.

The model-based ankle balancer was tuned for straight legs; after a walk the legs are in the gait's bent-knee posture and it
loses balance within a second. The walking policy stands stably in that posture (it was trained with random arm loads and
shoves), so it keeps control through the pick. It plugs into the simulator's `balancer` hook, so the safety monitor and the
arm skills work unchanged."""
from __future__ import annotations
import numpy as np
from . import gait as G
from .balance import StandingBalancer


class PolicyStander(StandingBalancer):
    def __init__(self, sim, walker):
        super().__init__(sim); self.w = walker; self.acc = 0.0

    def capture(self):
        self.ref = self._com_err_raw(); self.base = {}        # safety monitor compares COM drift against this reference

    def update(self, dt):
        self.acc += dt
        if self.acc + 1e-9 < G.DT: return
        self.acc -= G.DT; w = self.w; d = self.sim.d
        obs = G.observation(d, w.pel, np.zeros(3), w.phase, d.qpos[7:19] - G.CROUCH, d.qvel[6:18], w.last_a)
        a = np.clip(w.policy.predict(obs, deterministic=True)[0], -1, 1)
        w.filt = G.SMOOTH * a + (1 - G.SMOOTH) * w.filt; w.last_a = a
        self.sim.target[:G.LEG] = G.CROUCH + G.ACT_SCALE * w.filt


def stand_with_policy(sim, walker, stop_secs=1.0, settle_secs=0.5):
    """Slow the gait to a stop, then keep balancing with the same policy while the arms work."""
    walker.cmd[:] = 0
    for _ in range(int(stop_secs / G.DT)): walker.step(np.zeros(3))
    sim.balancer = PolicyStander(sim, walker); sim.balancer.capture()
    sim.step(int(settle_secs / sim.m.opt.timestep))

def resume_walking(sim, walker):
    sim.balancer = None            # the walker drives the legs again; gains were never changed, so there is no jolt


def stand_fast(sim, walker, stop_secs=0.6, settle_secs=0.4):
    """Stop the gait and hand over to the stiff standing controller with minimal idle time (about 1.4 s in total)."""
    from .balance import StandingBalancer
    walker.cmd[:] = 0
    for _ in range(int(stop_secs / G.DT)): walker.step(np.zeros(3))
    walker.release(hook=getattr(walker, "frame", None))
    sim.balancer = StandingBalancer(sim); sim.balancer.prev = None; sim.balancer.capture()
    sim.step(int(settle_secs / sim.m.opt.timestep))
