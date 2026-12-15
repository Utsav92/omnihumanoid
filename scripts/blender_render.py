"""Photorealistic render of an exported run (scripts/export_blender.py) in a kitchen and house, with Blender Cycles.
Run: Blender -b --python scripts/blender_render.py -- anim.npz outdir start end width height samples
Every pose comes from the MuJoCo recording; only the look (geometry detail, materials, room, light) is new."""
import sys, os, json, math
import numpy as np, bpy, bmesh
from mathutils import Vector, Matrix, Quaternion

argv = sys.argv[sys.argv.index("--") + 1:]
ANIM, OUT, F0, F1, W, H, SPP = argv[0], argv[1], int(argv[2]), int(argv[3]), int(argv[4]), int(argv[5]), int(argv[6])
TEX = os.path.join(os.path.dirname(os.path.abspath(ANIM)), "..", "..", "omni", "sim", "assets_house")
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
D = np.load(ANIM, allow_pickle=True); G = json.loads(str(D["geoms"])); P, M = D["P"], D["M"]; N = len(P)

# ---------------------------------------------------------------- helpers
def mat(name, color=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, tex=None, scale=1.0, trans=0.0, ior=1.45, coat=0.0, emit=None, spec=0.5, bump=None):
    m = bpy.data.materials.get(name)
    if m: return m
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough; bsdf.inputs["Metallic"].default_value = metal; bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    if "Transmission Weight" in bsdf.inputs: bsdf.inputs["Transmission Weight"].default_value = trans
    if "Coat Weight" in bsdf.inputs: bsdf.inputs["Coat Weight"].default_value = coat
    if "Specular IOR Level" in bsdf.inputs: bsdf.inputs["Specular IOR Level"].default_value = spec
    if emit is not None:
        bsdf.inputs["Emission Color"].default_value = (*emit[:3], 1); bsdf.inputs["Emission Strength"].default_value = emit[3]
    if tex:
        img = bpy.data.images.load(os.path.join(TEX, tex)); t = nt.nodes.new("ShaderNodeTexImage"); t.image = img; t.projection = "BOX"; t.projection_blend = 0.25
        tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / scale,) * 3
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], t.inputs["Vector"]); nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        if bump:
            bn = nt.nodes.new("ShaderNodeBump"); bn.inputs["Strength"].default_value = bump; bn.inputs["Distance"].default_value = 0.002
            nt.links.new(t.outputs["Color"], bn.inputs["Height"]); nt.links.new(bn.outputs["Normal"], bsdf.inputs["Normal"])
    return m

def put(obj, m, parent=None, bevel=0.0, smooth=False):
    sc.collection.objects.link(obj)
    if m is not None: obj.data.materials.append(m)
    if parent is not None: obj.parent = parent
    if bevel:
        b = obj.modifiers.new("bev", "BEVEL"); b.width = bevel; b.segments = 3; b.limit_method = "ANGLE"
    if smooth:
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
        try: obj.data.set_sharp_from_angle(angle=math.radians(40))
        except Exception: pass
    return obj

def box(name, c, h, m, parent=None, bevel=0.0):
    """box with centre c and half extents h, real dimensions in the mesh (no object scale, so textures keep their size)"""
    me = bpy.data.meshes.new(name); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=2.0)
    for v in bm.verts: v.co = Vector((c[0] + v.co.x * h[0], c[1] + v.co.y * h[1], c[2] + v.co.z * h[2]))
    bm.to_mesh(me); bm.free(); return put(bpy.data.objects.new(name, me), m, parent, bevel)

def lathe(name, prof, m, parent=None, seg=64, smooth=True, close=False):
    """surface of revolution around local z from a list of (radius, z)"""
    me = bpy.data.meshes.new(name); V = []; F = []; n = len(prof)
    for (r, z) in prof:
        for k in range(seg): a = 2 * math.pi * k / seg; V.append((r * math.cos(a), r * math.sin(a), z))
    for i in range(n - 1):
        for k in range(seg): a, b = i * seg + k, i * seg + (k + 1) % seg; F.append((a, b, b + seg, a + seg))
    if close:
        for end, idx in ((0, 0), (1, n - 1)):
            if prof[idx][0] > 1e-6:
                V.append((0, 0, prof[idx][1])); c = len(V) - 1
                for k in range(seg): a, b = idx * seg + k, idx * seg + (k + 1) % seg; F.append((b, a, c) if end == 0 else (a, b, c))
    me.from_pydata(V, [], F); me.update(); return put(bpy.data.objects.new(name, me), m, parent, smooth=smooth)

def cyl(name, c, r, hz, m, parent=None, axis="z", seg=48, bevel=0.0):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=2 * hz, vertices=seg, location=c)
    o = bpy.context.active_object; bpy.context.collection.objects.unlink(o) if False else None
    if axis == "x": o.rotation_euler = (0, math.pi / 2, 0)
    if axis == "y": o.rotation_euler = (math.pi / 2, 0, 0)
    bpy.context.view_layer.update()
    if parent is not None: o.parent = parent
    o.name = name; o.data.materials.append(m)
    if bevel:
        b = o.modifiers.new("bev", "BEVEL"); b.width = bevel; b.segments = 2
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    try: o.data.set_sharp_from_angle(angle=math.radians(40))
    except Exception: pass
    return o

# ---------------------------------------------------------------- materials
M_WOOD = mat("floor_wood", tex="wood.png", scale=1.9, rough=0.38, coat=0.25, bump=0.15)
M_PLASTER = mat("plaster", (0.93, 0.91, 0.87), rough=0.9, tex="plaster.png", scale=2.0)
M_TILE = mat("tile", tex="tile.png", scale=0.6, rough=0.2, coat=0.3)
M_MARBLE = mat("marble", tex="marble.png", scale=1.2, rough=0.12, coat=0.6)
M_TABLEW = mat("tablewood", (0.62, 0.42, 0.26), rough=0.4, tex="wood.png", scale=2.4, coat=0.2)
M_CAB = mat("cabinet", (0.9, 0.9, 0.88), rough=0.35, coat=0.2)
M_CABW = mat("cabinet_wood", (0.35, 0.24, 0.16), rough=0.45, tex="wood.png", scale=1.0)
M_BRASS = mat("brass", (0.85, 0.62, 0.25), rough=0.25, metal=1.0)
M_STEEL = mat("steel", (0.75, 0.76, 0.78), rough=0.22, metal=1.0)
M_BLACK = mat("black", (0.02, 0.02, 0.025), rough=0.3, metal=0.2)
M_DARKMETAL = mat("darkmetal", (0.16, 0.17, 0.19), rough=0.35, metal=0.9)
M_CERAMIC = mat("ceramic", (0.96, 0.96, 0.94), rough=0.12, coat=0.8, spec=0.6)
M_CREAM = mat("cream", (0.9, 0.86, 0.74), rough=0.15, coat=0.7)
M_RED = mat("redplastic", (0.5, 0.015, 0.015), rough=0.3, coat=0.4)
M_GREEN = mat("greenplastic", (0.03, 0.38, 0.06), rough=0.3, coat=0.4)
M_BOTTLE = mat("bottleplastic", (0.1, 0.42, 0.95), rough=0.06, trans=0.9, ior=1.5, spec=0.8)
M_CAP = mat("cap", (0.93, 0.93, 0.96), rough=0.3)
M_LABEL = mat("label", (0.96, 0.96, 0.98), rough=0.5)
M_CRATE = mat("crate", (0.55, 0.37, 0.2), rough=0.6, tex="wood.png", scale=0.5)
M_RUG = mat("rug", tex="rug.png", scale=2.4, rough=1.0)
M_GLASS = mat("glass", (0.9, 0.95, 1.0), rough=0.0, trans=1.0, ior=1.45)
M_SOFA = mat("sofa", (0.35, 0.4, 0.45), rough=0.95)
M_PLANT = mat("plant", (0.1, 0.35, 0.12), rough=0.6)
M_POT = mat("pot", (0.75, 0.45, 0.32), rough=0.7)
M_LAWN = mat("lawn", (0.22, 0.38, 0.16), rough=1.0)
M_FRIDGE = mat("fridge", (0.78, 0.8, 0.82), rough=0.3, metal=0.8)
ROBOT_COL = {}

# ---------------------------------------------------------------- the animated objects (anchors follow the MuJoCo poses)
anchors = []; mesh_cache = {}
def anchor(name):
    e = bpy.data.objects.new(name, None); sc.collection.objects.link(e); e.rotation_mode = "QUATERNION"; return e
for j, g in enumerate(G):
    nm = g["name"] or (g["body"] + f"_{j}"); a = anchor(nm); anchors.append(a); t = g["type"]; s_ = g["size"]
    if t == 7:      # mesh: the robot, with its own surface colour
        k = g["mesh"]
        if k not in mesh_cache:
            V = D[f"v{k}"].astype(float); Fc = D[f"f{k}"]; me = bpy.data.meshes.new(f"m{k}"); me.from_pydata(V.tolist(), [], Fc.tolist()); me.update(); mesh_cache[k] = me
        r, gg, b, _ = g["rgba"]; col = (r, gg, b); key = tuple(round(c, 2) for c in col)
        if key not in ROBOT_COL: ROBOT_COL[key] = mat("robot_%d" % len(ROBOT_COL), tuple(c ** 2.2 for c in col), rough=0.32, metal=0.15, coat=0.3)
        o = bpy.data.objects.new(nm + "_mesh", mesh_cache[k].copy()); put(o, ROBOT_COL[key], a, smooth=True)
        o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
        try: o.data.set_sharp_from_angle(angle=math.radians(35))
        except Exception: pass
        continue
    if nm == "table_geom":      # table 2: solid wood top on four legs
        box("t_top", (0, 0, 0.325), (0.46, 0.31, 0.025), M_TABLEW, a, 0.006)
        for sx in (-1, 1):
            for sy in (-1, 1): box("t_leg", (sx * 0.40, sy * 0.25, 0.0), (0.03, 0.03, 0.30), M_TABLEW, a, 0.004)
        box("t_ap1", (0, 0.25, 0.27), (0.4, 0.012, 0.04), M_TABLEW, a); box("t_ap2", (0, -0.25, 0.27), (0.4, 0.012, 0.04), M_TABLEW, a)
    elif nm == "counter_geom":      # kitchen counter: cabinet with doors and a marble top
        box("c_body", (0, 0, -0.015), (0.26, 0.54, 0.335), M_CAB, a, 0.004); box("c_top", (0, 0, 0.335), (0.285, 0.565, 0.015), M_MARBLE, a, 0.003)
        box("c_kick", (0.0, 0, -0.34), (0.23, 0.5, 0.01), M_BLACK, a)
        for i in range(4):
            y = -0.405 + i * 0.27; box(f"c_door{i}", (-0.268, y, -0.02), (0.006, 0.125, 0.30), M_CAB, a, 0.004); box(f"c_inset{i}", (-0.276, y, -0.02), (0.003, 0.085, 0.26), M_CAB, a, 0.002)
            box(f"c_h{i}", (-0.292, y + 0.1, 0.17), (0.008, 0.008, 0.04), M_BRASS, a, 0.003)
    elif nm == "plate_geom":      # ceramic plate with a raised rim
        lathe("plate", [(0.0, -0.0045), (0.050, -0.0045), (0.072, -0.0030), (0.088, 0.0035), (0.0905, 0.0050), (0.0875, 0.0050), (0.082, 0.0025), (0.060, -0.0010), (0.0, -0.0010)], M_CERAMIC, a, seg=96)
    elif nm == "bottle_body":      # water bottle with a shoulder and a label
        lathe("bottle", [(0.0, -0.085), (0.026, -0.085), (0.0318, -0.078), (0.0322, 0.040), (0.030, 0.060), (0.022, 0.076), (0.0145, 0.085), (0.0135, 0.0855)], M_BOTTLE, a, close=True)
        lathe("label", [(0.0327, -0.025), (0.0327, 0.025)], M_LABEL, a, seg=64)
    elif nm == "bottle_cap":
        cyl("cap", (0, 0, 0), 0.0155, 0.014, M_CAP, a, bevel=0.0015)
    elif nm == "cup_body":
        lathe("cup", [(0.0, -0.045), (0.036, -0.045), (0.041, -0.04), (0.042, 0.045), (0.0385, 0.045), (0.036, 0.03), (0.0, 0.03)], M_CREAM, a, close=False)
    elif nm.startswith("box_red") or nm.startswith("box_green"):
        box("cube", (0, 0, 0), (0.03, 0.03, 0.03), M_RED if "red" in nm else M_GREEN, a, 0.003)
    elif nm.startswith("loc_wall") or nm.startswith("bloc_wall"):
        box("w", (0, 0, 0), s_, M_DARKMETAL, a, 0.0015)
    elif nm.startswith("rack"):
        box("r", (0, 0, 0), s_, M_STEEL, a, 0.001)
    elif nm == "crate_geom":
        box("cr", (0, 0, 0), (0.15, 0.15, 0.15), M_CRATE, a, 0.004)
        for sx in (-1, 1):
            for sy in (-1, 1): box("cp", (sx * 0.14, sy * 0.14, 0), (0.016, 0.016, 0.152), M_CABW, a, 0.003)
        for z in (-0.1, 0.1): box("cb", (0, 0, z), (0.152, 0.152, 0.012), M_CABW, a)
    elif nm == "drawer_cabinet_geom":
        box("dc", (0, 0, 0), s_, M_CAB, a, 0.004); box("dtop", (0, 0, s_[2] + 0.012), (s_[0] + 0.015, s_[1] + 0.015, 0.012), M_MARBLE, a, 0.003)
    elif nm == "drawer_front":
        box("df", (0, 0, 0), s_, M_CAB, a, 0.004); box("dfi", (-0.012, 0, 0), (0.004, s_[1] - 0.04, s_[2] - 0.03), M_CAB, a, 0.002)
    elif nm == "drawer_handle":
        cyl("dh", (0, 0, 0), 0.009, s_[1], M_BRASS, a, axis="y", seg=24)
    # drawer floor / inner walls are hidden inside the cabinet: left out

# ---------------------------------------------------------------- house: room, kitchen run, windows, furniture
X0, X1, Y0, Y1, ZH = -3.6, 2.4, -4.2, 2.6, 2.8
box("floor", ((X0 + X1) / 2, (Y0 + Y1) / 2, -0.02), ((X1 - X0) / 2, (Y1 - Y0) / 2, 0.02), M_WOOD)
box("ceiling", ((X0 + X1) / 2, (Y0 + Y1) / 2, ZH + 0.05), ((X1 - X0) / 2 + 0.2, (Y1 - Y0) / 2 + 0.2, 0.05), M_PLASTER)
def wall_x(x, sign, y0, y1, holes=()):      # wall plane at x (thickness 0.2 outward), with rectangular holes [(ya, yb, za, zb)]
    segs = [(y0, y1, 0, ZH)]
    for (ya, yb, za, zb) in holes:
        segs = [s for s in segs]; new = []
        for (a0, a1, b0, b1) in segs:
            if a1 <= ya or a0 >= yb: new.append((a0, a1, b0, b1)); continue
            if a0 < ya: new.append((a0, ya, b0, b1))
            if a1 > yb: new.append((yb, a1, b0, b1))
            new.append((max(a0, ya), min(a1, yb), b0, za)); new.append((max(a0, ya), min(a1, yb), zb, b1))
        segs = new
    for i, (a0, a1, b0, b1) in enumerate(segs):
        if a1 - a0 < 1e-3 or b1 - b0 < 1e-3: continue
        box(f"wall_x{x}_{i}", (x + sign * 0.1, (a0 + a1) / 2, (b0 + b1) / 2), (0.1, (a1 - a0) / 2, (b1 - b0) / 2), M_PLASTER)
def wall_y(y, sign, x0, x1, holes=()):
    segs = [(x0, x1, 0, ZH)]
    for (xa, xb, za, zb) in holes:
        new = []
        for (a0, a1, b0, b1) in segs:
            if a1 <= xa or a0 >= xb: new.append((a0, a1, b0, b1)); continue
            if a0 < xa: new.append((a0, xa, b0, b1))
            if a1 > xb: new.append((xb, a1, b0, b1))
            new.append((max(a0, xa), min(a1, xb), b0, za)); new.append((max(a0, xa), min(a1, xb), zb, b1))
        segs = new
    for i, (a0, a1, b0, b1) in enumerate(segs):
        if a1 - a0 < 1e-3 or b1 - b0 < 1e-3: continue
        box(f"wall_y{y}_{i}", ((a0 + a1) / 2, y + sign * 0.1, (b0 + b1) / 2), ((a1 - a0) / 2, 0.1, (b1 - b0) / 2), M_PLASTER)
wall_x(X1, +1, Y0 - 0.2, Y1 + 0.2, holes=[(-1.25, -0.25, 1.15, 2.1)])      # east: window over the sink
wall_x(X0, -1, Y0 - 0.2, Y1 + 0.2)
wall_y(Y1, +1, X0 - 0.2, X1 + 0.2, holes=[(-2.6, -0.8, 0.9, 2.3)])      # north: window
wall_y(Y0, -1, X0 - 0.2, X1 + 0.2, holes=[(-2.4, 0.5, 0.7, 2.35)])      # south: big window (behind the camera) lets the sun in
for (x, y, hx, hy) in ((X1 - 0.03, -0.75, 0.03, 0.55), (-1.5, Y0 + 0.03, 1.5, 0.03), (-1.7, Y1 - 0.03, 1.0, 0.03)):      # window frames (white)
    pass
def frame(c, h): box("frame", c, h, M_CAB, None, 0.004)
frame((X1 - 0.05, -1.25, 1.625), (0.05, 0.03, 0.5)); frame((X1 - 0.05, -0.25, 1.625), (0.05, 0.03, 0.5)); frame((X1 - 0.05, -0.75, 1.15), (0.05, 0.5, 0.03)); frame((X1 - 0.05, -0.75, 2.1), (0.05, 0.5, 0.03)); frame((X1 - 0.05, -0.75, 1.625), (0.04, 0.02, 0.5))
frame((-1.7, Y1 - 0.05, 0.9), (0.9, 0.05, 0.03)); frame((-1.7, Y1 - 0.05, 2.3), (0.9, 0.05, 0.03)); frame((-2.6, Y1 - 0.05, 1.6), (0.03, 0.05, 0.7)); frame((-0.8, Y1 - 0.05, 1.6), (0.03, 0.05, 0.7)); frame((-1.7, Y1 - 0.05, 1.6), (0.02, 0.04, 0.7))
# outside: lawn under the windows so the view is not empty
box("lawn", (0, 0, -0.3), (30, 30, 0.1), M_LAWN)
# baseboards
for c, h in (((X1 - 0.01, (Y0 + Y1) / 2, 0.06), (0.012, (Y1 - Y0) / 2, 0.06)), ((X0 + 0.01, (Y0 + Y1) / 2, 0.06), (0.012, (Y1 - Y0) / 2, 0.06)), (((X0 + X1) / 2, Y1 - 0.01, 0.06), ((X1 - X0) / 2, 0.012, 0.06)), (((X0 + X1) / 2, Y0 + 0.01, 0.06), ((X1 - X0) / 2, 0.012, 0.06))): box("base", c, h, M_CAB)
# kitchen run along the east wall: base cabinets, marble top, tile backsplash, upper cabinets, sink, range, hood, fridge
XR = X1 - 0.31
def run(y0, y1, name="base"):
    box(f"{name}_body", (XR, (y0 + y1) / 2, 0.44), (0.30, (y1 - y0) / 2, 0.44), M_CAB, None, 0.004)
    n = max(int(round((y1 - y0) / 0.6)), 1); w = (y1 - y0) / n
    for i in range(n):
        yc = y0 + w * (i + 0.5); box("door", (XR - 0.303, yc, 0.43), (0.007, w / 2 - 0.006, 0.40), M_CAB, None, 0.004); box("doori", (XR - 0.312, yc, 0.43), (0.003, w / 2 - 0.07, 0.34), M_CAB, None, 0.002)
        box("knob", (XR - 0.325, yc + w / 2 - 0.07, 0.78), (0.01, 0.008, 0.045), M_BRASS, None, 0.003)
run(-2.35, 2.2); box("kick", (XR + 0.02, -0.1, 0.04), (0.27, 2.2, 0.04), M_BLACK)
box("counter_top", (XR - 0.02, -0.075, 0.905), (0.34, 2.28, 0.018), M_MARBLE, None, 0.003)
box("bs1", (X1 - 0.012, (-2.355 - 1.25) / 2, 1.35), (0.012, (-1.25 + 2.355) / 2, 0.43), M_TILE); box("bs2", (X1 - 0.012, (-0.25 + 2.2) / 2, 1.35), (0.012, (2.2 + 0.25) / 2, 0.43), M_TILE); box("bs3", (X1 - 0.012, -0.75, 1.035), (0.012, 0.5, 0.115), M_TILE)
box("fridge", (XR + 0.05, -3.45, 0.93), (0.34, 0.42, 0.93), M_FRIDGE, None, 0.01); box("fridge_door_line", (XR - 0.295, -3.45, 1.02), (0.002, 0.42, 0.003), M_BLACK); box("fridge_h1", (XR - 0.32, -3.12, 1.25), (0.012, 0.012, 0.3), M_STEEL, None, 0.004); box("fridge_h2", (XR - 0.32, -3.12, 0.55), (0.012, 0.012, 0.18), M_STEEL, None, 0.004)
for (y0, y1) in ((-2.3, -1.3), (-0.2, 0.9), (0.9, 2.2)):      # upper cabinets (the middle stretch is left open for the window)
    box("upper", (X1 - 0.17, (y0 + y1) / 2, 1.95), (0.17, (y1 - y0) / 2, 0.45), M_CAB, None, 0.004)
    n = max(int(round((y1 - y0) / 0.55)), 1); w = (y1 - y0) / n
    for i in range(n): yc = y0 + w * (i + 0.5); box("udoor", (X1 - 0.343, yc, 1.95), (0.007, w / 2 - 0.006, 0.43), M_CAB, None, 0.004); box("uknob", (X1 - 0.355, yc + w / 2 - 0.06, 1.62), (0.01, 0.008, 0.04), M_BRASS, None, 0.003)
box("sink", (XR - 0.02, -0.75, 0.918), (0.25, 0.38, 0.012), M_STEEL, None, 0.004); box("sink_inner", (XR - 0.02, -0.75, 0.925), (0.21, 0.34, 0.008), M_BLACK)
cyl("tap_base", (X1 - 0.13, -0.75, 0.99), 0.018, 0.07, M_STEEL); cyl("tap_neck", (X1 - 0.2, -0.75, 1.07), 0.011, 0.11, M_STEEL, axis="x", seg=24)
for yy in (1.2, 1.6): cyl("burner", (XR - 0.05, yy, 0.925), 0.09, 0.005, M_BLACK)      # hob
box("hood", (X1 - 0.23, 1.4, 1.75), (0.23, 0.45, 0.07), M_STEEL, None, 0.01)
# under-cabinet strip lights (warm)
box("strip", (X1 - 0.33, 1.55, 1.47), (0.02, 0.65, 0.006), mat("strip", (1, 0.8, 0.5), emit=(1.0, 0.75, 0.45, 12)))
# living area to the west: rug, sofa, plant, shelf, picture (all out of the robot's way)
box("rug", (-2.4, -0.5, 0.004), (0.9, 1.4, 0.004), M_RUG)
box("sofa_base", (-3.15, -0.5, 0.25), (0.42, 1.0, 0.2), M_SOFA, None, 0.03); box("sofa_back", (-3.45, -0.5, 0.55), (0.1, 1.0, 0.32), M_SOFA, None, 0.04)
for yy in (-1.5, 0.5): box("sofa_arm", (-3.15, yy, 0.42), (0.42, 0.09, 0.18), M_SOFA, None, 0.03)
box("coffee", (-2.3, -0.5, 0.2), (0.35, 0.5, 0.02), M_TABLEW, None, 0.004)
for sx in (-1, 1):
    for sy in (-1, 1): box("coffee_leg", (-2.3 + sx * 0.3, -0.5 + sy * 0.45, 0.1), (0.02, 0.02, 0.1), M_TABLEW)
cyl("pot", (-3.3, 1.9, 0.2), 0.17, 0.2, M_POT, bevel=0.004)
for k in range(9):
    a = k * 0.7; lathe("leaf", [(0.0, 0.0), (0.05, 0.16), (0.0, 0.34)], M_PLANT, None, seg=3, smooth=False).location = (-3.3 + 0.1 * math.cos(a), 1.9 + 0.1 * math.sin(a), 0.4)
box("shelf", (X0 + 0.15, 1.6, 1.4), (0.15, 0.7, 0.02), M_CABW, None, 0.003); box("shelf2", (X0 + 0.15, 1.6, 1.85), (0.15, 0.7, 0.02), M_CABW, None, 0.003)
for i, (c, col) in enumerate(((0.5, (0.8, 0.15, 0.1)), (0.25, (0.1, 0.4, 0.7)), (0.4, (0.9, 0.8, 0.2)), (0.3, (0.2, 0.55, 0.3)))): box("book", (X0 + 0.15, 1.1 + i * 0.07, 1.4 + 0.02 + c / 4 * 0.5), (0.1, 0.03, c / 4 * 0.5 + 0.0), mat(f"book{i}", col, rough=0.6))
box("picture", (X0 + 0.03, -0.5, 1.7), (0.02, 0.55, 0.35), mat("pic", (0.2, 0.3, 0.45), rough=0.8)); box("picture_in", (X0 + 0.05, -0.5, 1.7), (0.005, 0.45, 0.27), mat("pic2", (0.85, 0.7, 0.45), rough=0.9))
# pendant lamps over the table-2 area and counter
for (x, y) in ((0.5, 0.0), (0.25, -1.7)):
    cyl("cord", (x, y, 2.45), 0.004, 0.35, M_BLACK, seg=8); lathe("shade", [(0.05, 2.12), (0.2, 1.98), (0.21, 1.97)], M_BRASS, None, seg=48).location = (x, y, 0); box("bulb", (x, y, 2.07), (0.04, 0.04, 0.02), mat("bulb", (1, 0.9, 0.7), emit=(1, 0.85, 0.6, 60)))

# ---------------------------------------------------------------- lights and world
def area(name, loc, size, power, color=(1, 0.96, 0.9), rot=(0, 0, 0)):
    l = bpy.data.lights.new(name, "AREA"); l.energy = power; l.size = size[0]; l.size_y = size[1]; l.shape = "RECTANGLE"; l.color = color
    o = bpy.data.objects.new(name, l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = rot; return o
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.4; sun.angle = math.radians(1.6); sun.color = (1.0, 0.93, 0.82)
so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so); so.rotation_euler = Vector((0.45, 0.9, -0.55)).to_track_quat("-Z", "Y").to_euler()
area("fill1", (-0.3, -0.4, 2.7), (1.6, 1.2), 160); area("fill2", (0.3, -1.9, 2.7), (1.6, 1.2), 140)
area("window_s", (-1.0, Y0 - 0.6, 1.5), (3.0, 1.6), 380, (0.85, 0.92, 1.0), (math.pi / 2, 0, 0))
wd = bpy.data.worlds.new("w"); sc.world = wd; wd.use_nodes = True; nt = wd.node_tree; sky = nt.nodes.new("ShaderNodeTexSky"); None
try: sky.sun_elevation = math.radians(38); sky.sun_rotation = math.radians(110); sky.sun_disc = False
except Exception: pass
nt.links.new(sky.outputs["Color"], nt.nodes["Background"].inputs["Color"]); nt.nodes["Background"].inputs["Strength"].default_value = 0.5

# ---------------------------------------------------------------- camera
cd = bpy.data.cameras.new("cam"); cd.lens = 34; cd.sensor_width = 36; cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
EL, AZ, DIST = math.radians(-18), math.radians(50), 2.3
FWD = Vector((math.cos(EL) * math.cos(AZ), math.cos(EL) * math.sin(AZ), math.sin(EL)))
R = sc.render; R.engine = "CYCLES"; R.resolution_x, R.resolution_y, R.resolution_percentage = W, H, 100; R.image_settings.file_format = "PNG"; R.film_transparent = False
cy = sc.cycles; cy.samples = SPP; cy.use_denoising = True; cy.max_bounces = 6; cy.diffuse_bounces = 3; cy.glossy_bounces = 4; cy.transmission_bounces = 6; cy.transparent_max_bounces = 6
cy.caustics_reflective = False; cy.caustics_refractive = False; cy.sample_clamp_indirect = 10.0
try:
    cy.denoiser = "OPENIMAGEDENOISE"
except Exception: pass
pr = bpy.context.preferences.addons["cycles"].preferences
try:
    pr.compute_device_type = "METAL"; pr.get_devices()
    for dv in pr.devices: dv.use = True
    cy.device = "GPU"
except Exception as e: print("GPU not set:", e)
sc.view_settings.view_transform = "AgX"; sc.view_settings.exposure = -0.5

# ---------------------------------------------------------------- frame loop
for fi in range(F0, min(F1, N)):
    for j, a in enumerate(anchors):
        a.location = Vector(P[fi, j].tolist()); a.rotation_quaternion = Matrix(M[fi, j].reshape(3, 3).tolist()).to_quaternion()
    look = Vector(D["look"][fi].tolist()); pos = look - DIST * FWD
    cam.location = pos; cam.rotation_euler = FWD.to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(OUT, f"f{fi:05d}.png"); bpy.ops.render.render(write_still=True)
    print("done", fi, flush=True)
