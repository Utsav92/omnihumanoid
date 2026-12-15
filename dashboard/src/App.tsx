import { useEffect, useRef, useState } from "react";

type Msg = {
  t: number; status: string; estop: boolean; reason: string; fps: number; third: string; rgb: string; depth: string;
  detections: { label: string; pos: number[]; conf: number }[]; joints: number[]; torque: number[];
  imu: { gyro: number[]; acc: number[] }; com: number[]; pelvis: number[]; wrist_force: number[]; grip: number;
  plan: { instruction: string; clarification: string | null; steps: { skill: string; args: Record<string, unknown>; success: string; failure: string; recovery: string; timeout: number }[] } | null;
  events: { t: number; kind: string; node: string; detail: string }[]; scene_graph: string[][]; moved: number;
  memory: { id: number; label: string; pos: number[]; room: string; last_seen: number }[];
};

function Trace({ values, color = "#4da3ff" }: { values: number[]; color?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!, g = c.getContext("2d")!; c.width = 300; c.height = 70; g.clearRect(0, 0, 300, 70);
    if (values.length < 2) return; const mx = Math.max(...values, 1e-6), mn = Math.min(...values, 0);
    g.strokeStyle = color; g.beginPath();
    values.forEach((v, i) => { const x = (i / (values.length - 1)) * 300, y = 66 - ((v - mn) / (mx - mn || 1)) * 60; i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();
  }, [values, color]);
  return <canvas ref={ref} />;
}

export default function App() {
  const [m, setM] = useState<Msg | null>(null); const [text, setText] = useState("pick up the blue bottle and put it on the plate");
  const [force, setForce] = useState<number[]>([]); const [comx, setComx] = useState<number[]>([]); const ws = useRef<WebSocket | null>(null);
  const [online, setOnline] = useState(false);
  useEffect(() => {
    let alive = true;
    const connect = () => {
      const s = new WebSocket("ws://localhost:8000/ws"); ws.current = s;
      s.onopen = () => setOnline(true); s.onclose = () => { setOnline(false); if (alive) setTimeout(connect, 1000); };
      s.onmessage = e => { const d: Msg = JSON.parse(e.data); setM(d);
        setForce(f => [...f.slice(-120), Math.hypot(d.wrist_force[3], d.wrist_force[4], d.wrist_force[5])]);
        setComx(f => [...f.slice(-120), d.com[0]]); };
    }; connect(); return () => { alive = false; ws.current?.close(); };
  }, []);
  const send = (o: object) => ws.current?.send(JSON.stringify(o));
  const ok = m && !m.estop;
  return (<div className="app">
    <div className="top"><b>OmniHumanoid</b><span className={online ? "ok" : "bad"}>{online ? "● backend online" : "● offline"}</span>
      {m && <><span>sim t={m.t.toFixed(1)}s</span><span>{m.fps.toFixed(0)} msg/s</span><span className={ok ? "ok" : "bad"}>{m.estop ? `E-STOP: ${m.reason}` : "safety ok"}</span><span>status: {m.status}</span></>}
      <span className="dim" style={{ marginLeft: "auto" }}>simulation only — tactile/force values are simulated</span></div>
    <div className="panel"><h3>Sensor streams</h3>
      {m && <><div className="feed"><img src={`data:image/jpeg;base64,${m.rgb}`} /><small>head RGB + detections</small></div>
        <div className="feed"><img src={`data:image/jpeg;base64,${m.depth}`} /><small>depth</small></div>
        <h3>wrist force |F| (N, sim)</h3><Trace values={force} color="#ffb020" />
        <h3>COM x (m)</h3><Trace values={comx} color="#35d07f" />
        <h3>IMU</h3><div className="dim">gyro {m.imu.gyro.join(", ")}<br />acc {m.imu.acc.join(", ")}</div>
        <h3>Detections</h3>{m.detections.map((d, i) => <div key={i}>{d.label} <span className="dim">{d.pos.join(", ")} c={d.conf.toFixed(2)}</span></div>)}</>}
    </div>
    <div className="panel center"><h3>Live simulation (third person)</h3>{m && <img src={`data:image/jpeg;base64,${m.third}`} />}</div>
    <div className="panel"><h3>Controller</h3>
      <div className="row"><input value={text} onChange={e => setText(e.target.value)} onKeyDown={e => e.key === "Enter" && send({ type: "instruction", text })} />
        <button onClick={() => send({ type: "instruction", text })}>Run</button></div>
      <div className="row"><button onClick={() => send({ type: "pause" })}>Pause/Resume</button><button onClick={() => send({ type: "reset" })}>Reset</button>
        <button className="stop" onClick={() => send({ type: "estop" })}>E-STOP</button></div>
      {m?.plan && <><h3>Plan</h3>{m.plan.clarification && <div className="warn">{m.plan.clarification}</div>}
        {m.plan.steps.map((s, i) => <div className="step" key={i}><b>{s.skill}</b> {JSON.stringify(s.args)}<br /><span className="dim">ok: {s.success} · recover: {s.recovery}</span></div>)}</>}
      <h3>Spatial memory</h3>{m?.memory.map(o => <div key={o.id}>{o.label} <span className="dim">{o.pos.join(", ")} {o.room}</span></div>)}
      <div className="dim">objects moved: {m?.moved ?? 0}</div>
      <h3>Scene graph</h3>{m?.scene_graph.slice(0, 8).map((r, i) => <div className="dim" key={i}>{r.join(" ")}</div>)}
    </div>
    <div className="panel bottom"><h3>Execution timeline (task events)</h3>
      {m?.events.map((e, i) => <div className="ev" key={i}><span className="dim">{e.t.toFixed(1)}s</span>
        <b className={e.kind === "failure" || e.kind === "abort" ? "bad" : e.kind === "recovery" ? "warn" : "ok"}>{e.kind}</b><span>{e.node}</span><span className="dim">{e.detail}</span></div>)}
    </div>
  </div>);
}
