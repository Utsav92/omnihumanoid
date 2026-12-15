"""A house kitchen and dining area around the task, for rendering only.

Everything added here is visual (contype/conaffinity 0, no joints), so it neither changes the physics nor the joint layout: a recorded run replays one to one in this scene.
Textures are generated procedurally (wood planks, subway tile, marble, plaster) into omni/sim/assets_house/ the first time."""
from __future__ import annotations
import os
import numpy as np
import cv2
import mujoco

G = mujoco.mjtGeom
ASSETS = os.path.join(os.path.dirname(__file__), "assets_house")


def _noise(rng, h, w, scale):
    n = rng.random((h // scale + 2, w // scale + 2)).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)


def make_textures(force=False):
    os.makedirs(ASSETS, exist_ok=True)
    rng = np.random.default_rng(7); S = 2048
    out = {}
    # wooden floor: planks of 12 cm, each with its own tone and long grain
    p = os.path.join(ASSETS, "wood.png"); out["wood"] = p
    if force or not os.path.exists(p):
        img = np.zeros((S, S, 3), np.float32); npl = 16; ph = S // npl
        base = np.array([0.52, 0.34, 0.20])
        for i in range(npl):
            tone = 0.82 + 0.3 * rng.random(); y0 = i * ph
            grain = _noise(rng, ph, S, 3) * 0.5 + _noise(rng, ph, S, 40) * 0.5
            grain = cv2.resize(grain[:ph // 8], (S, ph))        # stretch the grain along the plank
            shift = int(rng.random() * S); grain = np.roll(grain, shift, axis=1)
            for c in range(3): img[y0:y0 + ph, :, c] = base[c] * tone * (0.78 + 0.45 * grain)
            img[y0:y0 + 3] *= 0.45                              # the gap between planks
            for k in range(1 + int(rng.integers(0, 2))):        # butt joints
                x0 = int(rng.random() * S); img[y0:y0 + ph, x0:x0 + 3] *= 0.5
        cv2.imwrite(p, np.clip(img[:, :, ::-1] * 255, 0, 255).astype(np.uint8))
    # white subway tile
    p = os.path.join(ASSETS, "tile.png"); out["tile"] = p
    if force or not os.path.exists(p):
        img = np.ones((S, S, 3), np.float32) * 0.93; th, tw = S // 16, S // 8
        for r in range(16):
            off = (tw // 2) if r % 2 else 0
            for c in range(-1, 9):
                x0 = c * tw + off; tone = 0.96 + 0.05 * rng.random(); img[r * th + 4:(r + 1) * th - 2, max(x0 + 4, 0):max(min(x0 + tw - 2, S), 0)] = tone
        img *= 0.97 + 0.03 * _noise(rng, S, S, 64)[:, :, None]
        cv2.imwrite(p, np.clip(img[:, :, ::-1] * 255, 0, 255).astype(np.uint8))
    # marble: pale stone with soft veins
    p = os.path.join(ASSETS, "marble.png"); out["marble"] = p
    if force or not os.path.exists(p):
        x, y = np.meshgrid(np.linspace(0, 6, S), np.linspace(0, 6, S)); n = _noise(rng, S, S, 128) * 3 + _noise(rng, S, S, 32) * 0.8
        vein = np.abs(np.sin((x * 1.1 + y * 0.7 + n * 2.2) * 3.0)); vein = np.clip(1 - vein * 6, 0, 1) ** 2
        base = np.array([0.90, 0.89, 0.87]); img = base[None, None, :] * (0.96 + 0.05 * _noise(rng, S, S, 16)[:, :, None]) - vein[:, :, None] * np.array([0.28, 0.27, 0.25])
        cv2.imwrite(p, np.clip(img[:, :, ::-1] * 255, 0, 255).astype(np.uint8))
    # warm plaster wall
    p = os.path.join(ASSETS, "plaster.png"); out["plaster"] = p
    if force or not os.path.exists(p):
        img = np.array([0.90, 0.86, 0.78])[None, None, :] * (0.95 + 0.07 * _noise(rng, S, S, 8)[:, :, None] + 0.03 * _noise(rng, S, S, 128)[:, :, None])
        cv2.imwrite(p, np.clip(img[:, :, ::-1] * 255, 0, 255).astype(np.uint8))
    # linen rug
    p = os.path.join(ASSETS, "rug.png"); out["rug"] = p
    if force or not os.path.exists(p):
        S2 = 1024; yy, xx = np.mgrid[0:S2, 0:S2]; weave = 0.5 + 0.5 * np.sin(xx * 0.9) * np.sin(yy * 0.9)
        img = np.array([0.55, 0.62, 0.66])[None, None, :] * (0.85 + 0.15 * weave[:, :, None]); b = 70
        img[b:b + 14, b:S2 - b] = 0.25; img[S2 - b - 14:S2 - b, b:S2 - b] = 0.25; img[b:S2 - b, b:b + 14] = 0.25; img[b:S2 - b, S2 - b - 14:S2 - b] = 0.25
        cv2.imwrite(p, np.clip(img[:, :, ::-1] * 255, 0, 255).astype(np.uint8))
    return out


def _vis(parent, name, typ, pos, size, rgba=None, mat=None, euler=None, **kw):
    g = parent.add_geom(name=name, type=typ, pos=list(pos), size=list(size), contype=0, conaffinity=0, group=1, **kw)
    if rgba is not None: g.rgba = list(rgba)
    if mat: g.material = mat
    if euler is not None: g.euler = list(euler)
    return g


def decorate(spec: mujoco.MjSpec, res=(2160, 3840)) -> None:
    """Add the house to a compiled-later spec. Call after the environment builder."""
    tx = make_textures(); wb = spec.worldbody; T = mujoco.mjtTexture.mjTEXTURE_2D; R = mujoco.mjtTextureRole.mjTEXROLE_RGB
    for name, rep, refl, spec_, shin in (("wood", (7, 7), 0.18, 0.35, 0.5), ("tile", (3, 1), 0.05, 0.4, 0.6), ("marble", (1, 1), 0.12, 0.7, 0.8), ("plaster", (2, 2), 0.0, 0.05, 0.05), ("rug", (1, 1), 0.0, 0.0, 0.0)):
        spec.add_texture(name=f"{name}_tex", type=T, file=tx[name]); m = spec.add_material(name=f"{name}_mat", texrepeat=list(rep), texuniform=True, reflectance=refl, specular=spec_, shininess=shin)
        m.textures[R] = f"{name}_tex"
    for n, rgba, refl, spc, shn in (("steel", [0.78, 0.79, 0.82, 1], 0.25, 0.9, 0.9), ("cab", [0.93, 0.92, 0.88, 1], 0.03, 0.25, 0.4), ("cabdark", [0.20, 0.27, 0.34, 1], 0.05, 0.3, 0.5), ("oak", [0.60, 0.42, 0.26, 1], 0.04, 0.3, 0.4),
                                    ("black", [0.05, 0.05, 0.06, 1], 0.2, 0.8, 0.8), ("glass", [0.85, 0.92, 0.98, 1], 0.0, 0.0, 0.0), ("green", [0.20, 0.42, 0.22, 1], 0.0, 0.15, 0.2), ("pot", [0.75, 0.40, 0.28, 1], 0.0, 0.2, 0.3)):
        spec.add_material(name=f"{n}_mat", rgba=rgba, reflectance=refl, specular=spc, shininess=shn)
    sky = spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.62, 0.78, 0.97], rgb2=[0.92, 0.95, 0.98], width=512, height=512)
    spec.geom("floor").material = "wood_mat"
    for l in spec.lights: l.diffuse = [0.0, 0.0, 0.0]; l.specular = [0.0, 0.0, 0.0]
    for nm, mat in (("counter_geom", "marble_mat"), ("table_geom", "oak_mat")):
        try: spec.geom(nm).material = mat; spec.geom(nm).rgba = [1, 1, 1, 1]
        except Exception: pass
    B, C = G.mjGEOM_BOX, G.mjGEOM_CYLINDER
    X0, Y0 = 1.30, 1.95            # the back wall (x) and the window wall (y)
    # --- walls and skirting
    _vis(wb, "wall_back", B, [X0 + 0.05, -0.3, 1.4], [0.05, 3.3, 1.4], mat="plaster_mat")
    _vis(wb, "wall_side", B, [-0.7, Y0 + 0.05, 1.4], [2.1, 0.05, 1.4], mat="plaster_mat")
    _vis(wb, "skirt_back", B, [X0 - 0.01, -0.3, 0.06], [0.015, 3.3, 0.06], [0.95, 0.95, 0.93, 1])
    _vis(wb, "skirt_side", B, [-0.7, Y0 - 0.01, 0.06], [2.1, 0.015, 0.06], [0.95, 0.95, 0.93, 1])
    # --- kitchen run along the back wall: base cabinets, stone top, tile splashback, wall cabinets, sink and hob
    for k, y in enumerate(np.arange(-0.55, 1.75, 0.46)):
        _vis(wb, f"base{k}", B, [1.0, y + 0.23, 0.45], [0.30, 0.225, 0.45], mat="cab_mat")
        _vis(wb, f"basedoor{k}", B, [0.695, y + 0.23, 0.45], [0.006, 0.20, 0.40], mat="cabdark_mat" if k % 2 else "cab_mat")
        _vis(wb, f"basehandle{k}", C, [0.68, y + 0.23, 0.72], [0.008, 0.07, 0], mat="steel_mat", euler=[1.5708, 0, 0])
    _vis(wb, "worktop", B, [0.99, 0.6, 0.915], [0.34, 1.20, 0.025], mat="marble_mat")
    _vis(wb, "splash", B, [X0 - 0.015, 0.6, 1.2], [0.012, 1.20, 0.30], mat="tile_mat")
    for k, y in enumerate(np.arange(-0.55, 1.75, 0.58)):
        _vis(wb, f"wall{k}", B, [1.12, y + 0.29, 1.85], [0.18, 0.28, 0.32], mat="cab_mat")
        _vis(wb, f"walldoor{k}", B, [0.935, y + 0.29, 1.85], [0.006, 0.255, 0.29], mat="cabdark_mat" if k % 2 == 0 else "cab_mat")
        _vis(wb, f"wallhandle{k}", C, [0.92, y + 0.29, 1.62], [0.007, 0.06, 0], mat="steel_mat", euler=[1.5708, 0, 0])
    _vis(wb, "sink", B, [1.0, 0.25, 0.936], [0.20, 0.22, 0.004], mat="steel_mat"); _vis(wb, "sinkbasin", B, [1.0, 0.25, 0.925], [0.17, 0.19, 0.003], rgba=[0.55, 0.57, 0.6, 1])
    _vis(wb, "tap", C, [1.22, 0.25, 1.02], [0.012, 0.09, 0], mat="steel_mat"); _vis(wb, "tapspout", C, [1.14, 0.25, 1.11], [0.01, 0.07, 0], mat="steel_mat", euler=[0, 1.5708, 0])
    _vis(wb, "hob", B, [1.0, 1.15, 0.944], [0.26, 0.30, 0.003], mat="black_mat")
    for k, (dx, dy) in enumerate(((-0.1, -0.12), (-0.1, 0.12), (0.1, -0.12), (0.1, 0.12))): _vis(wb, f"burner{k}", C, [1.0 + dx, 1.15 + dy, 0.949], [0.07, 0.002, 0], rgba=[0.15, 0.15, 0.17, 1])
    _vis(wb, "hood", B, [1.15, 1.15, 1.62], [0.15, 0.32, 0.05], mat="steel_mat"); _vis(wb, "hoodflue", B, [1.22, 1.15, 2.0], [0.08, 0.12, 0.35], mat="steel_mat")
    # --- refrigerator
    _vis(wb, "fridge", B, [1.0, -1.15, 0.95], [0.32, 0.38, 0.95], mat="steel_mat")
    _vis(wb, "fridgeline", B, [0.678, -1.15, 1.32], [0.004, 0.37, 0.004], rgba=[0.2, 0.2, 0.2, 1])
    _vis(wb, "fridgeh1", B, [0.665, -0.85, 1.6], [0.012, 0.012, 0.18], mat="black_mat"); _vis(wb, "fridgeh2", B, [0.665, -0.85, 0.95], [0.012, 0.012, 0.18], mat="black_mat")
    # --- window on the side wall with a sill, frame, mullions and curtains
    wy = Y0 - 0.01
    _vis(wb, "window", B, [-0.4, wy, 1.45], [0.80, 0.004, 0.62], mat="glass_mat", emission=0.9)
    for nm, p, s_ in (("wf_t", [-0.4, wy - 0.01, 2.08], [0.86, 0.02, 0.03]), ("wf_b", [-0.4, wy - 0.01, 0.82], [0.86, 0.025, 0.03]), ("wf_l", [-1.2, wy - 0.01, 1.45], [0.03, 0.02, 0.65]), ("wf_r", [0.4, wy - 0.01, 1.45], [0.03, 0.02, 0.65]), ("wf_m", [-0.4, wy - 0.01, 1.45], [0.012, 0.015, 0.62]), ("wf_h", [-0.4, wy - 0.01, 1.45], [0.80, 0.015, 0.012])):
        _vis(wb, nm, B, p, s_, [0.97, 0.97, 0.95, 1])
    _vis(wb, "curtL", B, [-1.38, wy - 0.05, 1.5], [0.14, 0.03, 0.78], [0.78, 0.70, 0.58, 1]); _vis(wb, "curtR", B, [0.58, wy - 0.05, 1.5], [0.14, 0.03, 0.78], [0.78, 0.70, 0.58, 1])
    _vis(wb, "curtrod", C, [-0.4, wy - 0.05, 2.30], [0.012, 1.1, 0], mat="black_mat", euler=[0, 1.5708, 0])
    # --- dining corner around table 2: rug, four chairs, pendant lamp
    _vis(wb, "rug", B, [0.25, -1.70, 0.004], [1.25, 0.95, 0.004], mat="rug_mat")
    def chair(nm, x, y, yaw):
        c, s_ = np.cos(yaw), np.sin(yaw); rot = lambda dx, dy: [x + c * dx - s_ * dy, y + s_ * dx + c * dy]
        _vis(wb, f"{nm}_seat", B, rot(0, 0) + [0.45], [0.22, 0.22, 0.02], mat="oak_mat", euler=[0, 0, yaw])
        _vis(wb, f"{nm}_back", B, rot(-0.205, 0) + [0.72], [0.015, 0.21, 0.24], mat="oak_mat", euler=[0, 0, yaw])
        for k, (dx, dy) in enumerate(((0.19, 0.19), (0.19, -0.19), (-0.19, 0.19), (-0.19, -0.19))): _vis(wb, f"{nm}_leg{k}", B, rot(dx, dy) + [0.215], [0.014, 0.014, 0.215], mat="oak_mat", euler=[0, 0, yaw])
    chair("chA", 0.05, -2.22, np.pi / 2); chair("chB", 0.45, -2.22, np.pi / 2); chair("chC", -0.50, -1.70, 0.0); chair("chD", 1.0, -1.70, np.pi)
    _vis(wb, "cable", C, [0.25, -1.70, 2.25], [0.004, 0.45, 0], rgba=[0.1, 0.1, 0.1, 1]); _vis(wb, "shade", C, [0.25, -1.70, 1.82], [0.24, 0.07, 0], rgba=[0.96, 0.93, 0.85, 1], emission=0.6); _vis(wb, "bulb", G.mjGEOM_SPHERE, [0.25, -1.70, 1.75], [0.05, 0, 0], rgba=[1, 0.95, 0.8, 1], emission=1.0)
    # --- details: plant, bowl of fruit on the table, framed pictures, island pendants
    _vis(wb, "pot", C, [1.1, -1.95, 0.14], [0.14, 0.14, 0], mat="pot_mat")
    for k, (dx, dy, dz, r) in enumerate(((0, 0, 0.42, 0.2), (0.1, 0.05, 0.6, 0.15), (-0.08, -0.06, 0.62, 0.14), (0.03, -0.1, 0.78, 0.12))): _vis(wb, f"leaf{k}", G.mjGEOM_SPHERE, [1.1 + dx, -1.95 + dy, dz], [r, 0, 0], mat="green_mat")
    _vis(wb, "frame1", B, [-0.2, wy - 0.015, 1.25], [0.001, 0.0, 0.0], [0, 0, 0, 0]) if False else None
    _vis(wb, "pic_frame", B, [X0- 0.03, -1.55, 1.55], [0.015, 0.38, 0.28], rgba=[0.15, 0.12, 0.1, 1]); _vis(wb, "pic", B, [X0 - 0.044, -1.55, 1.55], [0.003, 0.34, 0.24], rgba=[0.55, 0.68, 0.78, 1])
    _vis(wb, "pic_sun", G.mjGEOM_SPHERE, [X0 - 0.05, -1.45, 1.62], [0.07, 0, 0], rgba=[0.96, 0.8, 0.35, 1]); _vis(wb, "pic_hill", B, [X0 - 0.05, -1.55, 1.44], [0.002, 0.34, 0.08], rgba=[0.32, 0.52, 0.38, 1])
    # --- lighting: a low sun through the window, a warm pendant over the table, and fill
    L = mujoco.mjtLightType
    sun = wb.add_light(name="sun", type=L.mjLIGHT_DIRECTIONAL, pos=[-0.4, 3.0, 3.0], dir=[0.15, -0.8, -0.6], diffuse=[1.0, 0.95, 0.85], specular=[0.6, 0.6, 0.55]); sun.castshadow = True
    pend = wb.add_light(name="pendant", type=L.mjLIGHT_SPOT, pos=[0.25, -1.70, 1.74], dir=[0, 0, -1], cutoff=70, exponent=2.0, diffuse=[0.9, 0.78, 0.55], specular=[0.3, 0.25, 0.2]); pend.castshadow = True
    fill = wb.add_light(name="fill", type=L.mjLIGHT_DIRECTIONAL, pos=[-2.5, -2.5, 3.0], dir=[0.5, 0.5, -0.7], diffuse=[0.42, 0.45, 0.52], specular=[0.1, 0.1, 0.1]); fill.castshadow = False
    top = wb.add_light(name="ceiling", type=L.mjLIGHT_DIRECTIONAL, pos=[0, 0, 3], dir=[0.1, 0, -1], diffuse=[0.28, 0.27, 0.25], specular=[0.05, 0.05, 0.05]); top.castshadow = False
    v = spec.visual
    v.global_.offwidth = res[1]; v.global_.offheight = res[0]
    v.quality.shadowsize = 8192; v.quality.offsamples = 8
    v.headlight.ambient = [0.42, 0.42, 0.44]; v.headlight.diffuse = [0.1, 0.1, 0.1]; v.headlight.specular = [0.0, 0.0, 0.0]
    v.map.shadowclip = 8.0; v.map.znear = 0.02; v.map.zfar = 30.0
    v.rgba.haze = [0.85, 0.88, 0.92, 1]; v.map.haze = 0.02


def build_house_spec(res=(2160, 3840)):
    from .scene import build_spec
    from .envs import kitchen_task2
    def builder(spec):
        kitchen_task2(spec); decorate(spec, res)
    return build_spec(builder)
