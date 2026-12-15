"""Autonomous recovery agent: detect -> classify -> generate candidate corrections -> predict their outcomes with the
world model -> pick the safest feasible one -> execute -> verify. Retries are bounded by the task graph."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

GRASP_NOMINAL = np.array([0.0, -0.01, 0.0])


@dataclass
class FailureRecord:
    t_detect: float
    category: str
    evidence: dict
    candidates: list
    chosen: dict
    t_resolved: float | None = None
    resolved: bool | None = None


class RecoveryAgent:
    def __init__(self, sim, arm, perception, world_model=None, rng=None):
        self.s, self.arm, self.perc, self.wm = sim, arm, perception, world_model
        self.records: list[FailureRecord] = []
        self.rng = rng or np.random.default_rng(0)
        self.offset = GRASP_NOMINAL.copy()
        self.sensor_confidence = 1.0

    # -- classification from observable evidence only
    def classify(self, res) -> str:
        r = res.reason
        if "not found" in r: return "object_not_found"
        if "displaced" in r: return "unexpected_object_motion"
        if "no contact" in r: return "failed_grasp_missed"
        if "not lifted" in r: return "slip_or_weak_grasp"
        if "excessive" in r: return "excess_force"
        if "timeout" in r: return "timeout"
        return "unknown"

    def _candidates(self, category, obj_xy):
        base = self.offset
        cands = [dict(name="retry_same", offset=base.copy())]
        if category in ("failed_grasp_missed", "slip_or_weak_grasp", "unexpected_object_motion", "unknown"):
            for dx, dy in [(0.0, 0.01), (0.0, -0.01), (0.015, 0.0), (-0.015, 0.0), (0.0, 0.02)]:
                cands.append(dict(name=f"shift({dx:+.3f},{dy:+.3f})", offset=base + np.array([dx, dy, 0.0])))
        return cands

    def _score(self, cands, obj_xy):
        if self.wm is None:
            for c in cands: c.update(p_success=None, p_std=None, score=-np.linalg.norm(c["offset"][:2] - GRASP_NOMINAL[:2]))
            return cands
        X = np.array([[obj_xy[0], obj_xy[1], c["offset"][0], c["offset"][1]] for c in cands])
        mu, sd = self.wm.predict(X)
        for c, m, s in zip(cands, mu, sd):
            c.update(p_success=float(m[0]), p_std=float(s[0]), p_knock=float(m[1]), force=float(m[2]),
                     score=float(m[0] - sd[0][0] - 0.5 * m[1] - 0.3 * (m[2] > 150)))
        return cands

    def recover(self, res, target_provider, t=None):
        """Called by the task graph after a failure. Returns nothing; leaves the world ready for a retry."""
        s = self.s
        cat = self.classify(res)
        ev = dict(reason=res.reason, data={k: (float(v) if np.isscalar(v) else None) for k, v in (res.data or {}).items()},
                  pelvis_z=float(s.d.qpos[2]), com_ok=not (s.balancer and np.linalg.norm(s.balancer._com_err_raw() - s.balancer.ref) > 0.1))
        # 1-3: stabilise (release grip, clear the workspace), 4: re-observe
        self.arm.set_hand(np.array([0, 0.72, -1.74]), 0.0, 0.6)
        p = s.site_pos("right_grasp")
        self.arm.cart([[p[0], p[1] - 0.12, 0.95]], 0.1)
        pos = target_provider()
        if pos is None:
            rec = FailureRecord(s.time, "object_not_found", ev, [], dict(name="search"))
            self.records.append(rec); return
        cands = self._score(self._candidates(cat, pos[:2]), pos[:2])
        best = max(cands, key=lambda c: c["score"])
        self.offset = best["offset"].copy()
        self.records.append(FailureRecord(s.time, cat, ev, [{k: v for k, v in c.items() if k != "offset"} for c in cands],
                                          {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in best.items()}))

    def mark_resolved(self, ok: bool):
        for r in reversed(self.records):
            if r.resolved is None: r.resolved, r.t_resolved = ok, self.s.time

    def stats(self):
        done = [r for r in self.records if r.resolved is not None]
        return dict(failures=len(self.records), recovered=sum(1 for r in done if r.resolved),
                    mean_time_to_recovery=float(np.mean([r.t_resolved - r.t_detect for r in done if r.resolved])) if any(r.resolved for r in done) else None)
