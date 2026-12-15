"""Persistent object-level spatial memory + scene graph + 2D occupancy grid."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class ObjectRecord:
    oid: int
    label: str
    pos: np.ndarray
    size: tuple = (0.07, 0.07, 0.2)
    last_seen: float = 0.0
    confidence: float = 0.0
    room: str = "unknown"
    history: list = field(default_factory=list)      # (t, pos)


class SpatialMemory:
    ROOMS = {"kitchen": ((-1.0, 1.5), (-1.2, 1.2)), "living_room": ((-1.0, 1.5), (1.2, 4.0))}

    def __init__(self, assoc_dist=0.15, move_thresh=0.05):
        self.objs: dict[int, ObjectRecord] = {}
        self.next_id = 0; self.assoc = assoc_dist; self.move_thresh = move_thresh
        self.moved_log: list = []
        self.grid_res = 0.05; self.grid_origin = np.array([-1.5, -2.0]); self.grid = np.zeros((120, 120), np.float32)  # 6x6 m

    def room_of(self, p):
        for name, ((x0, x1), (y0, y1)) in self.ROOMS.items():
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1: return name
        return "unknown"

    def update(self, detections, t):
        counts = {}
        for d in detections: counts[d.label] = counts.get(d.label, 0) + 1
        known = {}
        for o in self.objs.values(): known[o.label] = known.get(o.label, 0) + 1
        for d in detections:
            best, bd = None, 1e9
            unique = counts[d.label] == 1 and known.get(d.label, 0) == 1      # a unique instance that moved, not a new object
            for o in self.objs.values():
                if o.label == d.label:
                    dist = np.linalg.norm(o.pos - d.centroid_world)
                    if dist < bd: best, bd = o, dist
            if best is not None and (bd < self.assoc or unique):
                if bd > self.move_thresh: self.moved_log.append((t, best.oid, best.label, best.pos.copy(), d.centroid_world.copy()))
                if bd > self.move_thresh and bd < 0.3 and len(best.history) and t - best.history[-1][0] < 1.0:   # being carried: log one move per ~second
                    if self.moved_log and self.moved_log[-1][1] == best.oid and t - self.moved_log[-1][0] < 1.0: self.moved_log.pop()
                best.pos = 0.6 * best.pos + 0.4 * d.centroid_world if bd < self.move_thresh else d.centroid_world.copy()
                best.last_seen, best.confidence = t, d.confidence
                best.history.append((t, best.pos.copy())); best.room = self.room_of(best.pos)
            else:
                if best is not None and bd >= self.assoc:       # same label far away: object relocated or a second instance
                    self.moved_log.append((t, best.oid, best.label, best.pos.copy(), d.centroid_world.copy()))
                o = ObjectRecord(self.next_id, d.label, d.centroid_world.copy(), last_seen=t, confidence=d.confidence,
                                 room=self.room_of(d.centroid_world)); o.history.append((t, o.pos.copy()))
                self.objs[o.oid] = o; self.next_id += 1

    def find(self, label=None, room=None):
        r = [o for o in self.objs.values() if (label is None or label in o.label) and (room is None or o.room == room)]
        return sorted(r, key=lambda o: -o.last_seen)

    def relations(self, a: ObjectRecord, b: ObjectRecord, facing=np.array([1.0, 0.0])):
        """Spatial relations of a relative to b, in the robot frame (x forward, y left)."""
        d = a.pos - b.pos; rel = []
        if np.linalg.norm(d[:2]) < 0.15 and d[2] > 0.03: rel.append("on_top_of")
        if np.linalg.norm(d[:2]) < 0.15 and d[2] < -0.03: rel.append("underneath")
        if np.linalg.norm(d[:2]) < 0.3: rel.append("next_to")
        if d[0] < -0.1: rel.append("in_front_of")      # closer to the robot than b
        if d[0] > 0.1: rel.append("behind")
        if d[1] > 0.1: rel.append("left_of")
        if d[1] < -0.1: rel.append("right_of")
        return rel

    def scene_graph(self):
        objs = list(self.objs.values())
        return [(a.label, r, b.label) for a in objs for b in objs if a is not b for r in self.relations(a, b)
                if r in ("on_top_of", "next_to", "left_of", "right_of")]

    # occupancy
    def mark(self, p, r=0.0, val=1.0):
        i = ((np.asarray(p[:2]) - self.grid_origin) / self.grid_res).astype(int)
        n = int(np.ceil(r / self.grid_res))
        for dx in range(-n, n + 1):
            for dy in range(-n, n + 1):
                x, y = i[0] + dx, i[1] + dy
                if 0 <= x < 120 and 0 <= y < 120: self.grid[x, y] = val

    def mark_box(self, c, half, inflate=0.0):
        lo = ((np.asarray(c[:2]) - np.asarray(half[:2]) - inflate - self.grid_origin) / self.grid_res).astype(int)
        hi = ((np.asarray(c[:2]) + np.asarray(half[:2]) + inflate - self.grid_origin) / self.grid_res).astype(int)
        self.grid[max(lo[0], 0):min(hi[0] + 1, 120), max(lo[1], 0):min(hi[1] + 1, 120)] = 1.0

    def moved_objects(self, since=0.0):
        return [(t, lab, np.round(a, 2), np.round(b, 2)) for t, _, lab, a, b in self.moved_log if t >= since]
