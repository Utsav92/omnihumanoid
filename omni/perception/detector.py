"""Classical RGB-D perception: colour segmentation + depth back-projection into the world frame.
This is a placeholder for learned detectors (YOLO/SAM2/DINOv2) — it is real image processing, not ground truth."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2
import mujoco

COLORS = {  # HSV ranges (OpenCV: H 0-179)
    "blue_bottle": ((100, 120, 60), (130, 255, 255)),
    "red_object": ((0, 120, 80), (8, 255, 255)),
    "green_object": ((45, 100, 50), (80, 255, 255)),
}


@dataclass
class Detection:
    label: str
    centroid_world: np.ndarray
    bbox: tuple
    pixels: int
    confidence: float


class RGBDPerception:
    def __init__(self, sim, cam="head_rgb", hw=(240, 320)):
        self.s, self.cam = sim, cam
        self.h, self.w = hw
        self.fovy = float(sim.m.cam_fovy[sim.m.camera(cam).id])
        self.f = 0.5 * self.h / np.tan(np.radians(self.fovy) / 2)
        self.use_depth = True
        self.degrade = 0.0   # 0..1 injected camera degradation (noise / dropout) for failure experiments

    def observe(self):
        s = self.s
        rgb = s.render(self.cam); depth = s.render(self.cam, depth=True)
        if self.degrade > 0:
            rng = np.random.default_rng(int(s.time * 1000) % 2**31)
            rgb = np.clip(rgb.astype(float) + rng.normal(0, 60 * self.degrade, rgb.shape), 0, 255).astype(np.uint8)
            depth = np.where(rng.random(depth.shape) < self.degrade * 0.8, np.nan, depth)
        return rgb, depth

    def _pixel_to_world(self, u, v, z):
        d, m = self.s.d, self.s.m
        cid = m.camera(self.cam).id
        R = d.cam_xmat[cid].reshape(3, 3); pos = d.cam_xpos[cid]
        # MuJoCo camera looks along -z, x right, y up
        xc = (u - self.w / 2) * z / self.f; yc = -(v - self.h / 2) * z / self.f
        pc = np.stack([xc, yc, -z], -1)
        return pos + pc @ R.T

    def _mono(self, label, us, vs, st, plane_z=0.70):
        d, m = self.s.d, self.s.m; cid = m.camera(self.cam).id; R = d.cam_xmat[cid].reshape(3, 3); pos = d.cam_xpos[cid]
        u, v = float(us.mean()), float(vs.max())            # bottom edge of the blob touches the support plane
        ray = R @ np.array([(u - self.w / 2) / self.f, -(v - self.h / 2) / self.f, -1.0]); t = (plane_z - pos[2]) / ray[2]
        c = pos + t * ray; c = c + np.array([0.0, 0.0, 0.085 if label == 'blue_bottle' else 0.0]); c[:2] += (c[:2] - pos[:2]) / np.linalg.norm(c[:2] - pos[:2]) * 0.032
        x, y, w, h = (int(st[k]) for k in (0, 1, 2, 3))
        return Detection(label, c, (x, y, x + w, y + h), int(st[cv2.CC_STAT_AREA]), 0.6)

    @staticmethod
    def _merge(dets, dist=0.12):
        """Fuse same-label blobs (e.g. an object split by an occluding hand) into one detection."""
        out = []
        for d in sorted(dets, key=lambda x: -x.pixels):
            for o in out:
                if o.label == d.label and np.linalg.norm(o.centroid_world[:2] - d.centroid_world[:2]) < dist and d.label == "blue_bottle":
                    w = o.pixels + d.pixels; o.centroid_world = (o.centroid_world * o.pixels + d.centroid_world * d.pixels) / w
                    o.bbox = (min(o.bbox[0], d.bbox[0]), min(o.bbox[1], d.bbox[1]), max(o.bbox[2], d.bbox[2]), max(o.bbox[3], d.bbox[3])); o.pixels = w; break
            else: out.append(d)
        return out

    def detect(self):
        rgb, depth = self.observe()
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        out = []
        for label, (lo, hi) in COLORS.items():
            mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
            if label == "red_object":
                mask |= cv2.inRange(hsv, np.array((172, 120, 80)), np.array((179, 255, 255)))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < 25:
                    continue
                vs, us = np.nonzero(lab == i)
                if not self.use_depth:      # monocular fallback: intersect the pixel ray with the known support-plane height
                    out.append(self._mono(label, us, vs, stats[i])); continue
                z = depth[vs, us]; good = np.isfinite(z) & (z > 0.1) & (z < 4.0)
                if good.sum() < 10:
                    continue
                pts = self._pixel_to_world(us[good], vs[good], z[good])
                # surface points only see the near side of the object: shift to the axis (radius prior 0.032 m)
                c = pts.mean(0)
                cam_p = self.s.d.cam_xpos[self.s.m.camera(self.cam).id]
                dirv = c - cam_p; dirv[2] = 0; dirv /= (np.linalg.norm(dirv) + 1e-9)
                c = c + dirv * (0.032 if label == "blue_bottle" else 0.0)
                if label == "blue_bottle":   # height prior: lowest visible point rests on the support surface
                    c[2] = float(np.percentile(pts[:, 2], 2)) + 0.085
                x, y, w, h = (int(stats[i, k]) for k in (0, 1, 2, 3))
                out.append(Detection(label, c, (x, y, x + w, y + h), int(stats[i, cv2.CC_STAT_AREA]),
                                     float(min(1.0, good.mean() * stats[i, cv2.CC_STAT_AREA] / 200))))
        return self._merge(out), rgb, depth
