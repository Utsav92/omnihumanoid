"""FastAPI + WebSocket backend. A single SimWorker thread owns MuJoCo (and its GL context); websocket clients receive
real telemetry, camera frames (JPEG), detections, task events and memory state. Nothing here is prerecorded."""
from __future__ import annotations
import asyncio, base64, json, threading, time, queue
import numpy as np, cv2, mujoco
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from ..sim.robot import G1Sim
from ..sim.envs import kitchen
from ..control.balance import StandingBalancer
from ..safety.validator import SafetyMonitor
from ..skills.manipulation import RightArm, SafetyStop
from ..perception.detector import RGBDPerception
from ..tasks.pick_place import build_pick_place
from ..memory.spatial import SpatialMemory
from ..language.parser import parse


BODIES = ["pelvis", "torso_link", "left_shoulder_pitch_link", "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_pitch_link", "right_elbow_link",
          "right_wrist_yaw_link", "left_hip_pitch_link", "left_knee_link", "left_ankle_roll_link", "right_hip_pitch_link", "right_knee_link", "right_ankle_roll_link"]
OBJECTS = ["bottle", "cup", "plate", "box_red", "box_green", "counter", "table"]


def jpg(img, q=70):
    ok, b = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q]); return base64.b64encode(b).decode()


class SimWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.cmds: "queue.Queue" = queue.Queue(); self.out: "queue.Queue" = queue.Queue(maxsize=4)
        self.paused = False; self.running_task = False; self.last_log = []; self.fps = 0.0

    def emit(self, msg):
        try: self.out.put_nowait(msg)
        except queue.Full:
            try: self.out.get_nowait()
            except queue.Empty: pass
            self.out.put_nowait(msg)

    def build(self):
        self.s = G1Sim(kitchen, render_hw=(240, 320)); self.s.balancer = StandingBalancer(self.s); self.s.reset()
        self.safety = SafetyMonitor(self.s); self.perc = RGBDPerception(self.s); self.mem = SpatialMemory()
        self.rend = mujoco.Renderer(self.s.m, 360, 480)
        self.cam = mujoco.MjvCamera(); self.cam.lookat[:] = [0.3, -0.1, 0.85]; self.cam.distance = 2.0; self.cam.azimuth = 135; self.cam.elevation = -18
        self.body_names = {self.s.m.body(i).name for i in range(self.s.m.nbody)}
        self.status = "idle"; self.plan = None; self.events = []; self.frame_i = 0; self.t_last = time.time()
        self.arm = RightArm(self.s, self.safety, recorder=self)

    def maybe_record(self):   # called by the skill layer every control tick
        self.frame_i += 1
        while not self.cmds.empty():
            c = self.cmds.get()
            if c["type"] == "estop": self.safety.trip("operator emergency stop")
            if c["type"] == "pause": self.paused = not self.paused
        while self.paused and not self.safety.estop: time.sleep(0.05)
        if self.frame_i % 10 == 0: self.publish()

    def publish(self):
        s = self.s; p = s.proprio()
        dets, rgb, depth = self.perc.detect()
        self.mem.update(dets, s.time)
        rgb_d = rgb[:, :, ::-1].copy()
        for d in dets:
            cv2.rectangle(rgb_d, d.bbox[:2], d.bbox[2:], (0, 255, 0), 1)
            cv2.putText(rgb_d, f"{d.label} {d.confidence:.2f}", (d.bbox[0], max(d.bbox[1] - 3, 9)), 0, 0.35, (0, 255, 0), 1)
        dv = cv2.applyColorMap((255 - np.clip(np.nan_to_num(depth) / 2.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        self.rend.update_scene(s.d, self.cam); tp = self.rend.render()
        now = time.time(); self.fps = 0.9 * self.fps + 0.1 / max(now - self.t_last, 1e-3); self.t_last = now
        self.emit(dict(
            t=s.time, status=self.status, estop=self.safety.estop, reason=self.safety.reason, fps=self.fps,
            third=jpg(tp), rgb=jpg(rgb_d[:, :, ::-1]), depth=jpg(dv[:, :, ::-1]),
            detections=[dict(label=d.label, pos=d.centroid_world.round(3).tolist(), conf=d.confidence) for d in dets],
            joints=p["qpos"].round(3).tolist(), torque=p["torque"].round(1).tolist(), imu=dict(gyro=p["imu_gyro"].round(3).tolist(), acc=p["imu_acc"].round(2).tolist()),
            bodies={n: s.body_pos(n).round(3).tolist() for n in BODIES}, objects={n: s.body_pos(n).round(3).tolist() for n in OBJECTS if n in self.body_names},
            com=p["com"].round(3).tolist(), pelvis=p["pelvis_pos"].round(3).tolist(),
            wrist_force=p["wrist_force"].round(1).tolist(), grip=float(self.arm.grip_level),
            plan=self.plan, events=([dict(t=round(e.t, 2), kind=e.kind, node=e.node, detail=e.detail) for e in self.runner.events] if getattr(self, 'runner', None) is not None and self.status == 'running' else self.events)[-30:], scene_graph=self.mem.scene_graph(), moved=len(self.mem.moved_log),
            memory=[dict(id=o.oid, label=o.label, pos=o.pos.round(3).tolist(), room=o.room, last_seen=o.last_seen) for o in self.mem.objs.values()]))

    def run_instruction(self, text):
        plan = parse(text, self.mem)
        self.plan = dict(instruction=text, clarification=plan.clarification,
                         steps=[dict(skill=s.skill, args=s.args, success=s.success, failure=s.failure, recovery=s.recovery, timeout=s.timeout) for s in plan.steps])
        if not plan.steps: self.status = "needs clarification"; return
        runner, state = build_pick_place(self.s, self.arm, self.perc, on_event=None)
        self.runner = runner; self.status = "running"; self.safety.reset()
        ok = runner.run()
        self.events = [dict(t=round(e.t, 2), kind=e.kind, node=e.node, detail=e.detail) for e in runner.events]
        self.status = "success" if ok else runner.status

    def run(self):
        self.build(); self.publish()
        while True:
            try: c = self.cmds.get(timeout=0.2)
            except queue.Empty:
                self.s.step(5); self.publish() if self.frame_i % 1 == 0 else None; self.frame_i += 1; continue
            if c["type"] == "instruction": self.run_instruction(c["text"])
            elif c["type"] == "reset":
                self.s.reset(); self.safety.reset(); self.arm = RightArm(self.s, self.safety, recorder=self); self.status = "idle"; self.events = []; self.plan = None
            self.publish()


app = FastAPI(title="OmniHumanoid")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
worker = SimWorker()


@app.on_event("startup")
def _start(): worker.start()


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    async def pump():
        while True:
            try: msg = worker.out.get_nowait()
            except queue.Empty: await asyncio.sleep(0.02); continue
            await sock.send_text(json.dumps(msg))
    task = asyncio.create_task(pump())
    try:
        while True:
            worker.cmds.put(json.loads(await sock.receive_text()))
    except WebSocketDisconnect:
        task.cancel()


@app.get("/health")
def health(): return dict(ok=True, sim_time=getattr(worker, "s", None) and worker.s.time)
