"""Dump a recorded multi-trip run (several --record npz files) for the Blender renderer: mesh geometry once, then every geom's world pose per frame."""
import sys, json, numpy as np, mujoco
from omni.sim.envs import ENVIRONMENTS, add_plate_locator, add_bottle_locator
from omni.sim.robot import G1Sim

STRIDE = int(sys.argv[1]); out = sys.argv[2]; files = sys.argv[3:]
d0 = np.load(files[0], allow_pickle=True)
def env(spec):
    ENVIRONMENTS["kitchen_task2"](spec)
    add_plate_locator(spec, [float(v) for v in d0["locator"]])
    b = d0["blocator"]; add_bottle_locator(spec, [float(b[0]), float(b[1])], float(b[2]), float(b[3]))
s = G1Sim(env, render_hw=(120, 160)); s.reset(); m = s.m
SCENE = {"counter", "table", "plate", "bottle", "cup", "box_red", "box_green", "box_red2", "drawer_cabinet", "drawer", "crate", "rack0", "rack1"}
keep = []
for i in range(m.ngeom):
    bn = m.body(m.geom_bodyid[i]).name
    if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH: ok = m.geom_group[i] == 2
    else: ok = bn in SCENE
    if ok: keep.append(i)
meshes = {}; geoms = []
for i in keep:
    g = dict(id=i, body=m.body(m.geom_bodyid[i]).name, name=m.geom(i).name, type=int(m.geom_type[i]), size=m.geom_size[i].tolist(), rgba=m.geom_rgba[i].tolist())
    if m.geom_matid[i] >= 0: g["rgba"] = m.mat_rgba[m.geom_matid[i]].tolist()
    if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
        k = int(m.geom_dataid[i]); g["mesh"] = k
        if k not in meshes:
            va, nv = m.mesh_vertadr[k], m.mesh_vertnum[k]; fa, nf = m.mesh_faceadr[k], m.mesh_facenum[k]
            meshes[k] = (m.mesh_vert[va:va + nv].copy(), m.mesh_face[fa:fa + nf].copy())
    geoms.append(g)
P, M, trip, tt, status, look = [], [], [], [], [], []
for ti, f in enumerate(files):
    d = np.load(f, allow_pickle=True); s.m.body_pos[s.m.body("table").id][:2] = d["table"]; lk = None
    for i, q in enumerate(d["qpos"]):
        if i % STRIDE: continue
        s.d.qpos[:] = q; mujoco.mj_forward(m, s.d)
        P.append(s.d.geom_xpos[keep].astype(np.float32)); M.append(s.d.geom_xmat[keep].astype(np.float32))
        tgt = np.array([q[0], q[1], 0.85]); lk = tgt if lk is None else lk + 0.08 * (tgt - lk); look.append(lk.copy())
        trip.append(ti); tt.append(i * 0.04); status.append(str(d["status"][i]))
np.savez_compressed(out, P=np.array(P), M=np.array(M), trip=np.array(trip), t=np.array(tt), status=np.array(status), look=np.array(look, np.float32),
                    geoms=json.dumps(geoms), meshes=np.array([k for k in meshes]), **{f"v{k}": v[0] for k, v in meshes.items()}, **{f"f{k}": v[1] for k, v in meshes.items()})
print("frames", len(P), "geoms", len(keep), "meshes", len(meshes))
