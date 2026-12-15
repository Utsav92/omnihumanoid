"""A* on the occupancy grid + footstep-free velocity-command path follower for the walking policy."""
from __future__ import annotations
import heapq
import numpy as np


def astar(grid, res, origin, start, goal):
    s = tuple(((np.asarray(start[:2]) - origin) / res).astype(int)); g = tuple(((np.asarray(goal[:2]) - origin) / res).astype(int))
    if grid[g] > 0.5: return None
    if grid[s] > 0.5:       # standing inside a safety margin (arm's length from a counter): plan from the nearest free cell
        free = np.argwhere(grid <= 0.5); d = np.linalg.norm(free - np.array(s), axis=1)
        if d.min() * res > 0.6: return None
        s = tuple(int(v) for v in free[np.argmin(d)])
    openq = [(0, s)]; came = {s: None}; cost = {s: 0.0}
    nb = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    while openq:
        _, c = heapq.heappop(openq)
        if c == g: break
        for dx, dy in nb:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < grid.shape[0] and 0 <= n[1] < grid.shape[1]) or grid[n] > 0.5: continue
            nc = cost[c] + np.hypot(dx, dy)
            if n not in cost or nc < cost[n]:
                cost[n] = nc; came[n] = c
                heapq.heappush(openq, (nc + np.hypot(n[0] - g[0], n[1] - g[1]), n))
    if g not in came: return None
    path = []; c = g
    while c is not None: path.append(origin + (np.array(c) + 0.5) * res); c = came[c]
    return path[::-1]


class PathFollower:
    """Turns a waypoint path into (vx, vy, wz) commands for the learned walking policy."""
    def __init__(self, vmax=0.8, wmax=0.8, lookahead=0.6, kd=0.0, dt=0.02, acc=None):
        self.vmax, self.wmax, self.look = vmax, wmax, lookahead; self.acc, self._vx = acc, 0.0      # acc: forward acceleration limit m/s^2 (a loaded walker fell when the command jumped to walking speed)
        self.kd, self.dt, self._yaw_prev = kd, dt, None       # kd > 0: damp the turn by the measured yaw rate so the walker does not overshoot the heading

    def command(self, pos, yaw, path):
        P = np.array(path)
        i = int(np.argmin(np.linalg.norm(P - pos[:2], axis=1)))
        j = i
        while j < len(P) - 1 and np.linalg.norm(P[j] - pos[:2]) < self.look: j += 1
        tgt = P[j]; d = tgt - pos[:2]; dist = np.linalg.norm(P[-1] - pos[:2])
        heading = np.arctan2(d[1], d[0]); err = (heading - yaw + np.pi) % (2 * np.pi) - np.pi
        rate = 0.0 if self._yaw_prev is None else ((yaw - self._yaw_prev + np.pi) % (2 * np.pi) - np.pi) / self.dt; self._yaw_prev = yaw
        wz = np.clip(1.8 * err - self.kd * rate, -self.wmax, self.wmax)
        vx = min(self.vmax, np.sqrt(2 * 0.45 * max(dist - 0.2, 0.0)) + 0.15) * max(0.0, np.cos(err)) ** 2   # brake on arrival
        if abs(err) > 0.7: vx = 0.0          # face the way first, then set off
        if self.acc: vx = min(vx, self._vx + self.acc * self.dt)
        self._vx = vx
        return np.array([vx, 0.0, wz]), dist


def approach(pos, yaw, goal_xy, goal_yaw, pos_tol, yaw_tol):
    """Last half metre: step straight to the spot (forward and sideways) while turning to the final heading."""
    d = np.asarray(goal_xy) - pos[:2]; c, s = np.cos(yaw), np.sin(yaw)
    ex, ey = c * d[0] + s * d[1], -s * d[0] + c * d[1]
    eyaw = (goal_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
    v = np.array([np.clip(1.4 * ex, -0.25, 0.45), np.clip(1.4 * ey, -0.22, 0.22)])
    n = np.linalg.norm(v)
    if np.hypot(*d) > pos_tol * 0.7 and n < 0.12: v *= 0.12 / max(n, 1e-6)        # a real step, not a shuffle
    if np.hypot(*d) <= pos_tol * 0.7: v *= 0.0
    wz = 0.0 if abs(eyaw) < yaw_tol * 0.7 else np.sign(eyaw) * np.clip(1.8 * abs(eyaw), 0.2, 0.6)
    return np.array([v[0], v[1], wz])
