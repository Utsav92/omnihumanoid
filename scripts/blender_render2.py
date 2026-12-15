"""Photorealistic render of an exported run (scripts/export_blender.py) in a kitchen and house, with Blender Cycles.
Run: Blender -b --python scripts/blender_render.py -- anim.npz outdir start end width height samples
Every pose comes from the MuJoCo recording; only the look (geometry detail, materials, room, light) is new."""
import sys, os, json, math
import numpy as np, bpy, bmesh
from mathutils import Vector, Matrix, Quaternion

argv = sys.argv[sys.argv.index("--") + 1:]
ANIM, OUT, F0, F1, W, H, SPP, SCHED = argv[0], argv[1], int(argv[2]), int(argv[3]), int(argv[4]), int(argv[5]), int(argv[6]), argv[7]
TEX = os.path.join(os.path.dirname(os.path.abspath(ANIM)), "..", "..", "omni", "sim", "assets_house")
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
D = np.load(ANIM, allow_pickle=True); G = json.loads(str(D["geoms"])); P, M = D["P"], D["M"]; N = len(P)

# ---------------------------------------------------------------- helpers
def mat(name, color=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, tex=None, scale=1.0, trans=0.0, ior=1.45, coat=0.0, emit=None, spec=0.5, bump=None, tint=None, aniso=0.0):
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
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        if tint is not None:
            mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1.0; mx.inputs[7].default_value = (*tint, 1)
            nt.links.new(t.outputs["Color"], mx.inputs[6]); nt.links.new(mx.outputs[2], bsdf.inputs["Base Color"])
        else: nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        if bump:
            bn = nt.nodes.new("ShaderNodeBump"); bn.inputs["Strength"].default_value = bump; bn.inputs["Distance"].default_value = 0.002
            nt.links.new(t.outputs["Color"], bn.inputs["Height"]); nt.links.new(bn.outputs["Normal"], bsdf.inputs["Normal"])
    m["ue"] = json.dumps(dict(color=list(color), rough=rough, metal=metal, tex=tex, scale=scale, trans=trans, coat=coat, emit=list(emit) if emit else None, tint=list(tint) if tint else None))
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


# ---------------------------------------------------------------- materials (polished kitchen)
def granite(name, base=(0.008, 0.008, 0.01), speck=(0.22, 0.21, 0.2), scale=420.0):
    """polished black granite: dense fine speckle over soft clouds, very glossy clear coat"""
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.06; b.inputs["Metallic"].default_value = 0.0
    if "Coat Weight" in b.inputs: b.inputs["Coat Weight"].default_value = 1.0; b.inputs["Coat Roughness"].default_value = 0.02
    tc = nt.nodes.new("ShaderNodeTexCoord"); n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = scale; n1.inputs["Detail"].default_value = 8.0; n1.inputs["Roughness"].default_value = 0.7
    n2 = nt.nodes.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 6.0; n2.inputs["Detail"].default_value = 3.0
    cr = nt.nodes.new("ShaderNodeValToRGB"); cr.color_ramp.elements[0].position = 0.55; cr.color_ramp.elements[1].position = 0.66
    cr.color_ramp.elements[0].color = (*base, 1); cr.color_ramp.elements[1].color = (*speck, 1)
    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.inputs[0].default_value = 0.25
    m["ue"] = json.dumps(dict(kind="granite", base=list(base), speck=list(speck), scale=scale))
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"]); nt.links.new(tc.outputs["Object"], n2.inputs["Vector"]); nt.links.new(n1.outputs["Fac"], cr.inputs["Fac"])
    mx.inputs[6].default_value = (*base, 1); nt.links.new(cr.outputs["Color"], mx.inputs[7]); nt.links.new(n2.outputs["Fac"], mx.inputs[0]); nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    return m
M_FLOOR = mat("floor_polished", (0.62, 0.62, 0.64), rough=0.035, tex="marble.png", scale=1.7, coat=1.0)
M_PLASTER = mat("plaster", (0.62, 0.61, 0.60), rough=0.85, tex="plaster.png", scale=2.0)
M_TILE = mat("tile", tex="tile.png", scale=0.55, rough=0.06, coat=1.0, tint=(0.16, 0.17, 0.19))
M_MARBLE = granite("granite")
M_GRANITE2 = granite("granite2", base=(0.02, 0.02, 0.022), speck=(0.3, 0.28, 0.25), scale=500.0)
M_TABLEW = mat("walnut", (0.22, 0.12, 0.07), rough=0.28, tex="wood.png", scale=1.6, coat=0.5, tint=(0.5, 0.32, 0.2))
M_CAB = mat("cabinet_lacquer", (0.02, 0.022, 0.026), rough=0.16, coat=1.0, metal=0.0)
M_CABW = mat("cabinet_wood", (0.25, 0.15, 0.09), rough=0.35, tex="wood.png", scale=1.0, coat=0.4)
M_BRASS = mat("brushed_steel_handle", (0.78, 0.79, 0.8), rough=0.28, metal=1.0)
M_STEEL = mat("steel", (0.8, 0.81, 0.83), rough=0.18, metal=1.0)
M_BLACK = mat("black", (0.015, 0.015, 0.018), rough=0.2, metal=0.1, coat=0.6)
M_DARKMETAL = mat("darkmetal", (0.12, 0.13, 0.15), rough=0.3, metal=0.9)
M_CERAMIC = mat("ceramic", (0.97, 0.97, 0.95), rough=0.08, coat=1.0, spec=0.7)
M_CREAM = mat("cream", (0.9, 0.86, 0.74), rough=0.12, coat=0.8)
M_RED = mat("redplastic", (0.5, 0.015, 0.015), rough=0.25, coat=0.8)
M_GREEN = mat("greenplastic", (0.03, 0.38, 0.06), rough=0.25, coat=0.8)
M_BOTTLE = mat("bottleplastic", (0.1, 0.42, 0.95), rough=0.05, trans=0.92, ior=1.5, spec=0.8)
M_CAP = mat("cap", (0.93, 0.93, 0.96), rough=0.25)
M_LABEL = mat("label", (0.96, 0.96, 0.98), rough=0.5)
M_CRATE = mat("basket", (0.45, 0.3, 0.16), rough=0.65, tex="wood.png", scale=0.4)
M_RUG = mat("rug", tex="rug.png", scale=2.4, rough=1.0)
M_GLASS = mat("glass", (0.92, 0.96, 1.0), rough=0.0, trans=1.0, ior=1.45)
M_WINEG = mat("wineglass", (0.1, 0.25, 0.12), rough=0.02, trans=0.95, ior=1.5)
M_SOFA = mat("sofa", (0.25, 0.28, 0.33), rough=0.95)
M_PLANT = mat("plant", (0.08, 0.3, 0.1), rough=0.55)
M_POT = mat("pot", (0.7, 0.42, 0.3), rough=0.7)
M_LAWN = mat("lawn", (0.2, 0.34, 0.14), rough=1.0)
M_FRIDGE = mat("fridge", (0.8, 0.82, 0.84), rough=0.2, metal=1.0)
M_LED = mat("led_green", (0.46, 0.73, 0.0), emit=(0.46, 0.73, 0.0, 14.0))
M_LEDW = mat("led_warm", (1, 0.8, 0.5), emit=(1.0, 0.75, 0.45, 10))
M_ORANGE = mat("orange", (0.9, 0.3, 0.02), rough=0.4, coat=0.2); M_APPLE = mat("apple", (0.55, 0.03, 0.02), rough=0.3, coat=0.5); M_LEMON = mat("lemon", (0.9, 0.75, 0.05), rough=0.45)
M_BREAD = mat("bread", (0.55, 0.33, 0.14), rough=0.8); M_COFFEE = mat("coffee", (0.05, 0.025, 0.012), rough=0.1, coat=0.5)
M_SPICE = [mat(f"spice{i}", c, rough=0.7) for i, c in enumerate(((0.6, 0.1, 0.05), (0.7, 0.55, 0.1), (0.15, 0.35, 0.1), (0.35, 0.2, 0.1), (0.8, 0.8, 0.75)))]
M_JAM = mat("jam", (0.45, 0.01, 0.02), rough=0.15, coat=0.6); M_PESTO = mat("pesto", (0.08, 0.3, 0.03), rough=0.2, coat=0.5)
ROBOT_COL = {}

def sphere(name, c, r, m, parent=None, sy=1.0):
    pr = [(r * math.sin(t), r * math.cos(t) * sy) for t in np.linspace(0.0, math.pi, 14)]
    o = lathe(name, pr, m, parent, seg=28); o.location = c; return o
def at(o, loc, rot=None, parent=None):
    o.location = loc
    if rot: o.rotation_euler = rot
    if parent is not None: o.parent = parent
    return o

# ---------------------------------------------------------------- the animated objects (anchors follow the MuJoCo poses)
anchors = []; mesh_cache = {}; ANCH = {}
def anchor(name):
    e = bpy.data.objects.new(name, None); sc.collection.objects.link(e); e.rotation_mode = "QUATERNION"; return e
for j, g in enumerate(G):
    nm = g["name"] or (g["body"] + f"_{j}"); a = anchor(nm); anchors.append(a); ANCH[nm] = j; t = g["type"]; s_ = g["size"]
    if t == 7:      # mesh: the robot, with its own surface colour
        k = g["mesh"]
        if k not in mesh_cache:
            V = D[f"v{k}"].astype(float); Fc = D[f"f{k}"]; me = bpy.data.meshes.new(f"m{k}"); me.from_pydata(V.tolist(), [], Fc.tolist()); me.update(); mesh_cache[k] = me
        r, gg, b, _ = g["rgba"]; col = (r, gg, b); key = tuple(round(c, 2) for c in col)
        if key not in ROBOT_COL: ROBOT_COL[key] = mat("robot_%d" % len(ROBOT_COL), tuple(c ** 2.2 for c in col), rough=0.28, metal=0.2, coat=0.5)
        o = bpy.data.objects.new(nm + "_mesh", mesh_cache[k].copy()); put(o, ROBOT_COL[key], a, smooth=True)
        continue
    if nm == "table_geom":      # table 2 is a built-in dishwasher with a polished granite top
        box("dw_body", (0, 0, -0.02), (0.44, 0.29, 0.31), M_CAB, a, 0.004); box("dw_top", (0, 0, 0.33), (0.47, 0.32, 0.02), M_MARBLE, a, 0.004)
        for sy in (-1, 1):
            box(f"dw_door{sy}", (0, sy * 0.296, -0.03), (0.425, 0.007, 0.285), M_FRIDGE, a, 0.004); box(f"dw_panel{sy}", (0, sy * 0.3, 0.255), (0.415, 0.008, 0.035), M_BLACK, a, 0.003)
            box(f"dw_disp{sy}", (0.30, sy * 0.309, 0.255), (0.05, 0.002, 0.014), M_LED, a); box(f"dw_btn{sy}", (-0.18, sy * 0.309, 0.255), (0.012, 0.002, 0.012), M_LEDW, a)
            cyl(f"dw_handle{sy}", (0, sy * 0.33, 0.19), 0.011, 0.33, M_BRASS, a, axis="x", seg=24)
            for sx in (-1, 1): box("dw_post", (sx * 0.31, sy * 0.318, 0.19), (0.008, 0.014, 0.008), M_BRASS, a, 0.002)
        box("dw_kick", (0, 0, -0.335), (0.42, 0.27, 0.015), M_BLACK, a)
    elif nm == "counter_geom":      # kitchen island: lacquer doors, granite top, green accent light at the base
        box("c_body", (0, 0, -0.015), (0.26, 0.54, 0.335), M_CAB, a, 0.004); box("c_top", (0, 0, 0.335), (0.29, 0.57, 0.015), M_MARBLE, a, 0.003)
        box("c_kick", (-0.02, 0, -0.335), (0.24, 0.5, 0.012), M_BLACK, a); box("c_led", (-0.262, 0, -0.318), (0.004, 0.5, 0.004), M_LED, a)
        for i in range(4):
            y = -0.405 + i * 0.27; box(f"c_door{i}", (-0.268, y, -0.02), (0.006, 0.128, 0.30), M_CAB, a, 0.004)
            box(f"c_h{i}", (-0.285, y + 0.1, 0.22), (0.008, 0.008, 0.07), M_BRASS, a, 0.003)
    elif nm == "plate_geom":
        lathe("plate", [(0.0, -0.0045), (0.050, -0.0045), (0.072, -0.0030), (0.088, 0.0035), (0.0905, 0.0050), (0.0875, 0.0050), (0.082, 0.0025), (0.060, -0.0010), (0.0, -0.0010)], M_CERAMIC, a, seg=96)
    elif nm == "bottle_body":
        lathe("bottle", [(0.0, -0.085), (0.026, -0.085), (0.0318, -0.078), (0.0322, 0.040), (0.030, 0.060), (0.022, 0.076), (0.0145, 0.085), (0.0135, 0.0855)], M_BOTTLE, a, close=True)
        lathe("label", [(0.0327, -0.025), (0.0327, 0.025)], M_LABEL, a, seg=64)
    elif nm == "bottle_cap": cyl("cap", (0, 0, 0), 0.0155, 0.014, M_CAP, a, bevel=0.0015)
    elif nm == "cup_body": lathe("cup", [(0.0, -0.045), (0.036, -0.045), (0.041, -0.04), (0.042, 0.045), (0.0385, 0.045), (0.036, 0.03), (0.0, 0.03)], M_CREAM, a, close=False); box("cuph", (0.052, 0, 0.0), (0.012, 0.004, 0.028), M_CREAM, a, 0.002)
    elif nm.startswith("box_red") or nm.startswith("box_green"):      # the 6 cm blocks are rendered as glass jars (same footprint and pose as the physics box)
        red = "red" in nm
        lathe("jar", [(0.0, -0.03), (0.026, -0.03), (0.0295, -0.026), (0.0300, 0.020), (0.0285, 0.026), (0.0, 0.026)], M_GLASS, a, seg=48)
        lathe("fill", [(0.0, -0.028), (0.0275, -0.0245), (0.0285, 0.018), (0.0, 0.018)], M_JAM if red else M_PESTO, a, seg=48)
        cyl("lid", (0, 0, 0.0285), 0.0298, 0.0045, M_BRASS if red else M_BLACK, a, bevel=0.001)
        box("jlabel", (0.0301, 0, -0.004), (0.0004, 0.016, 0.012), M_LABEL, a)
    elif nm.startswith("loc_wall") or nm.startswith("bloc_wall"): box("w", (0, 0, 0), s_, M_DARKMETAL, a, 0.0015)
    elif nm.startswith("rack"): box("r", (0, 0, 0), s_, M_STEEL, a, 0.001)
    elif nm == "crate_geom":      # produce basket with fruit
        box("cr", (0, 0, 0), (0.15, 0.15, 0.15), M_CRATE, a, 0.004)
        for sx in (-1, 1):
            for sy in (-1, 1): box("cp", (sx * 0.14, sy * 0.14, 0), (0.016, 0.016, 0.152), M_CABW, a, 0.003)
        for z in (-0.1, 0.1): box("cb", (0, 0, z), (0.152, 0.152, 0.012), M_CABW, a)
        for i, (x_, y_) in enumerate(((-0.07, -0.06), (0.06, -0.05), (0.0, 0.07), (0.08, 0.08), (-0.08, 0.07))): sphere("fruit", (x_, y_, 0.16), 0.055, (M_ORANGE, M_APPLE, M_LEMON)[i % 3], a)
    elif nm == "drawer_cabinet_geom":
        box("dc", (0, 0, 0), s_, M_CAB, a, 0.004); box("dtop", (0, 0, s_[2] + 0.012), (s_[0] + 0.02, s_[1] + 0.02, 0.012), M_MARBLE, a, 0.003); box("dled", (-s_[0] - 0.002, 0, -s_[2] + 0.02), (0.003, s_[1] - 0.02, 0.004), M_LED, a)
    elif nm == "drawer_front": box("df", (0, 0, 0), s_, M_CAB, a, 0.004)
    elif nm == "drawer_handle": cyl("dh", (0, 0, 0), 0.009, s_[1], M_BRASS, a, axis="y", seg=24)
    if nm in ("table_geom", "counter_geom", "drawer_cabinet_geom"): globals()["A_" + nm] = a

# ---------------------------------------------------------------- house: room, kitchen run, windows, furniture
X0, X1, Y0, Y1, ZH = -3.6, 2.4, -4.2, 2.6, 2.8
box("floor", ((X0 + X1) / 2, (Y0 + Y1) / 2, -0.02), ((X1 - X0) / 2, (Y1 - Y0) / 2, 0.02), M_FLOOR)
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


# ---------------------------------------------------------------- kitchen objects kept on the sides
def kettle(loc, parent=None):
    o = lathe("kettle", [(0.0, 0.0), (0.075, 0.0), (0.085, 0.03), (0.08, 0.1), (0.055, 0.16), (0.03, 0.185), (0.0, 0.19)], M_STEEL, parent, close=False); at(o, loc)
    box("kh", (0.085, 0, 0.12), (0.012, 0.012, 0.075), M_BLACK, o, 0.004); box("ksp", (-0.09, 0, 0.12), (0.035, 0.012, 0.012), M_STEEL, o, 0.003)
def toaster(loc, parent=None):
    o = box("toaster", (0, 0, 0.09), (0.15, 0.09, 0.09), M_STEEL, parent, 0.02); o.location = loc
    for dy in (-0.035, 0.035): box("slot", (0, dy, 0.18), (0.1, 0.008, 0.004), M_BLACK, o)
    box("lever", (0.155, 0, 0.12), (0.01, 0.02, 0.03), M_BLACK, o, 0.003)
def coffee(loc, parent=None):
    o = box("cm", (0, 0, 0.19), (0.11, 0.1, 0.19), M_BLACK, parent, 0.012); o.location = loc
    box("cm2", (0.0, -0.1, 0.3), (0.11, 0.06, 0.08), M_BLACK, o, 0.01)
    lathe("carafe", [(0.0, 0.02), (0.05, 0.02), (0.058, 0.08), (0.05, 0.16), (0.0, 0.16)], M_GLASS, o, seg=36).location = (0, -0.055, 0.0)
    lathe("coffee", [(0.0, 0.03), (0.048, 0.03), (0.054, 0.08), (0.0, 0.08)], M_COFFEE, o, seg=36).location = (0, -0.055, 0.0)
    box("cm_led", (0.0, -0.162, 0.3), (0.03, 0.002, 0.01), M_LED, o)
def mixer(loc, parent=None):
    o = box("mix_base", (0, 0, 0.02), (0.13, 0.09, 0.02), M_CERAMIC, parent, 0.01); o.location = loc
    box("mix_col", (-0.07, 0, 0.17), (0.05, 0.06, 0.15), M_CERAMIC, o, 0.02); box("mix_head", (0.0, 0, 0.3), (0.12, 0.055, 0.05), M_CERAMIC, o, 0.025)
    lathe("mix_bowl", [(0.0, 0.04), (0.07, 0.05), (0.09, 0.11), (0.1, 0.16), (0.095, 0.16), (0.0, 0.05)], M_STEEL, o, seg=48).location = (0.07, 0, 0.0)
def knife_block(loc, parent=None):
    o = box("kb", (0, 0, 0.09), (0.05, 0.075, 0.09), M_CABW, parent, 0.005); o.location = loc
    for i in range(4): box("kn", (0.0, -0.045 + i * 0.03, 0.2), (0.008, 0.007, 0.03), M_BLACK, o, 0.002)
def crock(loc, parent=None):
    o = lathe("crock", [(0.0, 0.0), (0.05, 0.0), (0.055, 0.14), (0.05, 0.14), (0.0, 0.01)], M_CERAMIC, parent, close=False); o.location = loc
    for i in range(5): a_ = i * 1.25; cyl("ut", (0.02 * math.cos(a_), 0.02 * math.sin(a_), 0.2), 0.006, 0.1, M_CABW, o, seg=8).rotation_euler = (0.18 * math.sin(a_), -0.18 * math.cos(a_), 0)
def board(loc, parent=None):
    o = box("board", (0, 0, 0.012), (0.15, 0.1, 0.012), M_CABW, parent, 0.004); o.location = loc
    sphere("loaf", (0.0, 0.0, 0.04), 0.075, M_BREAD, o, sy=0.55).scale = (1.5, 0.75, 1.0)
    for i in range(3): sphere("lem", (-0.1 + i * 0.015, 0.05 - i * 0.04, 0.045), 0.028, M_LEMON, o)
def bowl(loc, parent=None, fruit=True):
    o = lathe("bowl", [(0.0, 0.0), (0.04, 0.0), (0.08, 0.035), (0.11, 0.07), (0.105, 0.072), (0.075, 0.042), (0.0, 0.006)], M_CERAMIC, parent, seg=48); o.location = loc
    if fruit:
        for i, (x_, y_, z_, m_) in enumerate(((0, 0, 0.065, M_ORANGE), (0.05, 0.03, 0.06, M_APPLE), (-0.045, 0.035, 0.06, M_LEMON), (-0.02, -0.055, 0.06, M_APPLE), (0.04, -0.04, 0.062, M_ORANGE))): sphere("fr", (x_, y_, z_), 0.036, m_, o)
def spices(loc, parent=None):
    o = bpy.data.objects.new("spices", None); sc.collection.objects.link(o); o.location = loc
    if parent is not None: o.parent = parent
    for i in range(5):
        lathe("jar", [(0.0, 0.0), (0.03, 0.0), (0.03, 0.09), (0.0, 0.09)], M_GLASS, o, seg=24).location = (0, i * 0.075, 0)
        lathe("spc", [(0.0, 0.003), (0.027, 0.003), (0.027, 0.07), (0.0, 0.07)], M_SPICE[i], o, seg=24).location = (0, i * 0.075, 0); cyl("lid", (0, i * 0.075, 0.1), 0.031, 0.011, M_BLACK, o, seg=24)
def wine(loc, parent=None):
    o = bpy.data.objects.new("wine", None); sc.collection.objects.link(o); o.location = loc
    if parent is not None: o.parent = parent
    for i in range(2): lathe("wb", [(0.0, 0.0), (0.04, 0.0), (0.042, 0.2), (0.03, 0.26), (0.013, 0.33), (0.0, 0.33)], M_WINEG, o, seg=32).location = (0, i * 0.1, 0)
    for i in range(2): lathe("wg", [(0.0, 0.0), (0.03, 0.0), (0.004, 0.008), (0.004, 0.09), (0.03, 0.15), (0.034, 0.21), (0.0, 0.21)], M_GLASS, o, seg=32).location = (0.12, i * 0.1, 0)
def pot(loc, parent=None, r=0.11):
    o = lathe("potp", [(0.0, 0.0), (r, 0.0), (r, 0.12), (r - 0.005, 0.12), (0.0, 0.005)], M_STEEL, parent, close=False); o.location = loc
    lathe("lid", [(0.0, 0.14), (r, 0.125), (r, 0.12)], M_STEEL, o, seg=48); sphere("knob", (0, 0, 0.147), 0.014, M_BLACK, o)
def plant(loc, parent=None, s=1.0):
    o = cyl("pp", loc, 0.07 * s, 0.07 * s, M_POT, parent, bevel=0.003); 
    for k in range(10):
        a_ = k * 0.63; lathe("leaf", [(0.0, 0.0), (0.02, 0.08), (0.0, 0.17)], M_PLANT, o, seg=3, smooth=False).location = (0.03 * math.cos(a_), 0.03 * math.sin(a_), 0.07 * s); o.children[-1].rotation_euler = (0.5 * math.sin(a_), -0.5 * math.cos(a_), 0)
def mug(loc, parent=None, m=None):
    o = lathe("mug", [(0.0, 0.0), (0.038, 0.0), (0.04, 0.09), (0.036, 0.09), (0.0, 0.006)], m or M_CERAMIC, parent, seg=32); o.location = loc; box("mh", (0.048, 0, 0.05), (0.012, 0.004, 0.025), m or M_CERAMIC, o, 0.002)
# east run (counter top at z 0.923, wall at x 2.4)
TOP = 0.923; xr = 2.15
toaster((xr, -2.05, TOP)); coffee((xr + 0.05, -1.62, TOP)); mug((xr - 0.15, -1.62, TOP)); mug((xr - 0.15, -1.52, TOP), None, M_CABW)
kettle((xr, 0.2, TOP)); knife_block((xr + 0.12, 0.6, TOP)); board((xr + 0.02, 0.0 + 0.0, TOP + 0.0)); crock((xr + 0.12, 0.95, TOP + 0.0))
mixer((xr + 0.05, 2.0, TOP)); spices((2.3, 1.45, 1.4)); wine((xr + 0.1, -1.1, TOP)); pot((xr - 0.05, 1.2, TOP + 0.01)); pot((xr - 0.05, 1.6, TOP + 0.01), None, 0.09); bowl((xr, -0.05 + 0.5, TOP)); plant((2.3, -0.4, TOP + 0.0), None, 1.0)
for i in range(4): cyl("plates", (2.28, -2.1 + 0.0, 1.62 + i * 0.012), 0.11, 0.006, M_CERAMIC, None, seg=40)
for i in range(3): mug((2.25, 0.5 + i * 0.12, 1.5 + 0.0), None)

# ---------------------------------------------------------------- more kitchen and household (all clear of the robot's working area)
def fridge2(loc, w=0.46, d=0.38, h=0.95):      # French-door stainless refrigerator with bottom freezer, water dispenser and handles
    x, y, z = loc
    box("fr_body", (x, y, z + h), (d, w, h), M_FRIDGE, None, 0.012)
    for sgn in (-1, 1):
        box("fr_door", (x - d - 0.004, y + sgn * (w / 2 + 0.004), z + 1.3), (0.012, w / 2 - 0.006, 0.55), M_FRIDGE, None, 0.006); cyl("fr_h", (x - d - 0.05, y + sgn * 0.03, z + 1.3), 0.011, 0.38, M_STEEL, None, axis="z", seg=16)
    box("fr_fz", (x - d - 0.004, y, z + 0.38), (0.012, w - 0.004, 0.36), M_FRIDGE, None, 0.006); cyl("fr_fh", (x - d - 0.05, y, z + 0.62), 0.011, w - 0.1, M_STEEL, None, axis="y", seg=16)
    box("fr_disp", (x - d - 0.018, y - w / 2 - 0.0, z + 1.32), (0.004, 0.07, 0.1), M_BLACK); box("fr_ld", (x - d - 0.022, y - w / 2, z + 1.36), (0.002, 0.04, 0.006), M_LED)
def tower(loc, w=0.3, d=0.31):      # tall cabinet with built-in oven and microwave
    x, y, z = loc
    box("tw_body", (x, y, z + 1.1), (d, w, 1.1), M_CAB, None, 0.005)
    box("tw_oven", (x - d - 0.006, y, z + 0.95), (0.012, w - 0.03, 0.27), M_STEEL, None, 0.006); box("tw_win", (x - d - 0.02, y, z + 0.93), (0.003, w - 0.12, 0.15), M_BLACK); cyl("tw_oh", (x - d - 0.07, y, z + 1.17), 0.011, w - 0.08, M_STEEL, None, axis="y", seg=16)
    box("tw_micro", (x - d - 0.006, y, z + 1.55), (0.012, w - 0.03, 0.17), M_STEEL, None, 0.006); box("tw_mwin", (x - d - 0.02, y - 0.05, z + 1.55), (0.003, w - 0.2, 0.12), M_BLACK); box("tw_mled", (x - d - 0.02, y + w - 0.1, z + 1.55), (0.003, 0.05, 0.02), M_LED)
    for zz in (0.35, 1.95): box("tw_door", (x - d - 0.006, y, z + zz), (0.012, w - 0.03, 0.3 if zz < 1 else 0.17), M_CAB, None, 0.005)
def chair(loc, ang=0.0):
    c = bpy.data.objects.new("chair", None); sc.collection.objects.link(c); c.location = loc; c.rotation_euler = (0, 0, ang)
    box("seat", (0, 0, 0.45), (0.21, 0.21, 0.02), M_TABLEW, c, 0.006); box("back", (-0.2, 0, 0.72), (0.015, 0.2, 0.25), M_TABLEW, c, 0.006)
    for sx in (-1, 1):
        for sy in (-1, 1): box("leg", (sx * 0.18, sy * 0.18, 0.22), (0.015, 0.015, 0.22), M_BLACK, c)
def sofa_chair(loc, ang): chair(loc, ang)
# second refrigerator + oven tower at the south end of the east run
fridge2((XR + 0.05, -3.45, 0.0))
tower((XR + 0.0, -2.69, 0.0), 0.3, 0.31)
# dining set (west of the island, out of the robot's way) with pendant lamp
box("dtable_top", (-2.3, -2.7, 0.74), (0.55, 0.95, 0.03), M_MARBLE, None, 0.006)
for sx in (-1, 1):
    for sy in (-1, 1): box("dleg", (-2.3 + sx * 0.46, -2.7 + sy * 0.85, 0.36), (0.04, 0.04, 0.36), M_TABLEW, None, 0.004)
for yy in (-3.3, -2.7, -2.1): chair((-2.95, yy, 0.0), 0.0); chair((-1.65, yy, 0.0), math.pi)
bowl((-2.3, -2.7, 0.77)); wine((-2.35, -3.15, 0.77)); mug((-2.1, -2.2, 0.77)); mug((-2.5, -2.3, 0.77), None, M_CABW)
cyl("pend_cord", (-2.3, -2.7, 2.15), 0.004, 0.65, M_BLACK); lathe("pend", [(0.01, 0.0), (0.22, -0.0), (0.2, 0.18), (0.04, 0.28)], M_STEEL, None).location = (-2.3, -2.7, 1.5)
# tall bookshelf and floor lamp, coffee table, large plant, wall clock
box("bs_back", (X0 + 0.08, -3.2, 1.0), (0.02, 0.6, 1.0), M_CABW, None, 0.003)
for zz in (0.02, 0.5, 1.0, 1.5, 1.98): box("bs_shelf", (X0 + 0.2, -3.2, zz), (0.18, 0.6, 0.02), M_CABW, None, 0.003)
for sy in (-1, 1): box("bs_side", (X0 + 0.2, -3.2 + sy * 0.6, 1.0), (0.18, 0.02, 1.0), M_CABW, None, 0.003)
for i, zz in enumerate((0.52, 1.02, 1.52)):
    for k in range(9): box("book", (X0 + 0.2, -3.7 + k * 0.1 + 0.02 * (i % 2), zz + 0.14), (0.12, 0.022, 0.12 + 0.02 * ((k * 7 + i) % 3)), (M_RED, M_GREEN, M_BOTTLE, M_SOFA, M_CREAM)[(k + i) % 5], None, 0.002)
box("ctable", (-2.2, -0.5, 0.2), (0.4, 0.55, 0.2), M_TABLEW, None, 0.01); box("ctable_top", (-2.2, -0.5, 0.41), (0.42, 0.57, 0.012), M_GLASS, None, 0.004); bowl((-2.2, -0.5, 0.42), None, True); mug((-2.1, -0.3, 0.42))
cyl("fl_base", (-3.3, 1.7, 0.01), 0.15, 0.01, M_BLACK, None); cyl("fl_pole", (-3.3, 1.7, 0.8), 0.012, 0.8, M_BRASS, None); lathe("fl_shade", [(0.1, 0.0), (0.2, 0.0), (0.16, 0.3), (0.1, 0.3)], M_CREAM, None, close=False).location = (-3.3, 1.7, 1.55)
plant((-3.2, -3.95, 0.0), None, 2.2); plant((-0.2, 2.35, 0.0), None, 2.0)
cyl("clock", (X1 - 0.02, -3.2, 2.3), 0.22, 0.012, M_CERAMIC, None, axis="x", seg=48); box("clk_h", (X1 - 0.035, -3.2, 2.34), (0.004, 0.012, 0.09), M_BLACK); box("clk_m", (X1 - 0.035, -3.14, 2.3), (0.004, 0.06, 0.012), M_BLACK)
# island: back strip
sA = globals().get("A_counter_geom")
if sA is not None:
    bowl((0.19, -0.30, 0.35), sA); crock((0.19, -0.02, 0.35), sA); knife_block((0.19, 0.2, 0.35), sA)
sT = globals().get("A_table_geom")
if sT is not None:
    bowl((0.1, -0.22, 0.35), sT); board((0.32, -0.21, 0.35), sT); mug((-0.12, -0.22, 0.35), sT)
sD = globals().get("A_drawer_cabinet_geom")
if sD is not None:
    coffee((0.05, -0.12, 0.32), sD); mug((0.1, 0.18, 0.32), sD); toaster((-0.02, 0.2, 0.32), sD)


# ---------------------------------------------------------------- Unreal export: FBX per anchor + static room, material manifest (UE_EXPORT=dir)
UE_DIR = os.environ.get("UE_EXPORT"); SCHEDULE = json.load(open(SCHED))
if UE_DIR:
    os.makedirs(UE_DIR, exist_ok=True)
    def descend(o):
        out = [o]
        for c in o.children: out += descend(c)
        return out
    def uv_box(o):
        m0 = o.data.materials[0] if o.data.materials else None
        if m0 is None or "ue" not in m0: return
        u = json.loads(m0["ue"]); 
        if not u.get("tex"): return
        bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.cube_project(cube_size=u["scale"]); bpy.ops.object.mode_set(mode="OBJECT")
    def export(objs, path):
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs: o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.export_scene.fbx(filepath=path, use_selection=True, object_types={"MESH"}, apply_scale_options="FBX_SCALE_NONE", mesh_smooth_type="FACE", use_mesh_modifiers=True, add_leaf_bones=False, bake_anim=False, path_mode="STRIP")
    for o in list(sc.objects):
        if o.type == "MESH": uv_box(o)
    anch = {a.name: a for a in anchors}; man = {"anchors": {}, "static": None}; claimed = set()
    for nm, a in anch.items():
        ms = [o for o in descend(a) if o.type == "MESH"]
        for o in ms: claimed.add(o.name)
        if ms: export(ms, os.path.join(UE_DIR, "a_" + nm + ".fbx")); man["anchors"][nm] = "a_" + nm + ".fbx"
    rest = [o for o in sc.objects if o.type == "MESH" and o.name not in claimed and not any(c.name in anch for c in [o.parent] if c)]
    # static room: split into chunks so each FBX stays small and materials stay readable
    chunks = [rest[i:i + 150] for i in range(0, len(rest), 150)]; man["static"] = []
    for k, ch in enumerate(chunks): export(ch, os.path.join(UE_DIR, f"room_{k}.fbx")); man["static"].append(f"room_{k}.fbx")
    man["materials"] = {m.name: json.loads(m["ue"]) for m in bpy.data.materials if "ue" in m}
    man["tex_dir"] = TEX
    # per-frame poses in UE space (cm, y mirrored, rotator degrees) and the camera director
    SM = np.diag([1.0, -1.0, 1.0])
    def rot_of(Rm):
        Rm = SM @ Rm @ SM; t_ = np.trace(Rm)
        if t_ > 0: w_ = math.sqrt(1 + t_) / 2; x_ = (Rm[2, 1] - Rm[1, 2]) / (4 * w_); y_ = (Rm[0, 2] - Rm[2, 0]) / (4 * w_); z_ = (Rm[1, 0] - Rm[0, 1]) / (4 * w_)
        elif Rm[0, 0] > Rm[1, 1] and Rm[0, 0] > Rm[2, 2]:
            s_ = math.sqrt(1 + Rm[0, 0] - Rm[1, 1] - Rm[2, 2]) * 2; w_ = (Rm[2, 1] - Rm[1, 2]) / s_; x_ = 0.25 * s_; y_ = (Rm[0, 1] + Rm[1, 0]) / s_; z_ = (Rm[0, 2] + Rm[2, 0]) / s_
        elif Rm[1, 1] > Rm[2, 2]:
            s_ = math.sqrt(1 + Rm[1, 1] - Rm[0, 0] - Rm[2, 2]) * 2; w_ = (Rm[0, 2] - Rm[2, 0]) / s_; x_ = (Rm[0, 1] + Rm[1, 0]) / s_; y_ = 0.25 * s_; z_ = (Rm[1, 2] + Rm[2, 1]) / s_
        else:
            s_ = math.sqrt(1 + Rm[2, 2] - Rm[0, 0] - Rm[1, 1]) * 2; w_ = (Rm[1, 0] - Rm[0, 1]) / s_; x_ = (Rm[0, 2] + Rm[2, 0]) / s_; y_ = (Rm[1, 2] + Rm[2, 1]) / s_; z_ = 0.25 * s_
        return w_, x_, y_, z_
    def rotator(w, x, y, z):
        st = z * x - w * y; yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        if st < -0.4999995: return -90.0, yaw, (-yaw - 2 * math.degrees(math.atan2(x, w)) + 180) % 360 - 180   # pitch, yaw, roll
        if st > 0.4999995: return 90.0, yaw, (yaw - 2 * math.degrees(math.atan2(x, w)) + 180) % 360 - 180
        return math.degrees(math.asin(max(-1, min(1, 2 * st)))), yaw, math.degrees(math.atan2(-2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    names = list(anch.keys()); idx = [ANCH[n] for n in names]
    man["frames"] = len(SCHEDULE); man["names"] = names; man["pose"] = []
    prev = None
    for ii, (fi, _) in enumerate(SCHEDULE):
        row = []
        for j in idx:
            pp = P[fi, j]; Rm = M[fi, j].reshape(3, 3); pit, yaw, rol = rotator(*rot_of(Rm)); row.append([round(float(pp[0]) * 100, 2), round(float(-pp[1]) * 100, 2), round(float(pp[2]) * 100, 2), pit, yaw, rol])
        man["pose"].append(row)
    # unwrap angles so keys interpolate smoothly
    for k in range(len(names)):
        for c in (3, 4, 5):
            for ii in range(1, len(SCHEDULE)):
                a_, b_ = man["pose"][ii - 1][k][c], man["pose"][ii][k][c]
                while b_ - a_ > 180: b_ -= 360
                while b_ - a_ < -180: b_ += 360
                man["pose"][ii][k][c] = b_
    for row in man["pose"]:
        for r in row:
            for c in range(3, 6): r[c] = round(r[c], 3)
    man["cam"] = []
    globals()["DUMP"] = man["cam"]
    json.dump(man, open(os.path.join(UE_DIR, "manifest.json"), "w"))

# ---------------------------------------------------------------- lights and world (dark, high-contrast, polished reflections)
def area(name, loc, size, power, color=(1, 0.96, 0.9), rot=(0, 0, 0)):
    l = bpy.data.lights.new(name, "AREA"); l.energy = power; l.size = size[0]; l.size_y = size[1]; l.shape = "RECTANGLE"; l.color = color
    o = bpy.data.objects.new(name, l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = rot; return o
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.2; sun.angle = math.radians(1.2); sun.color = (1.0, 0.88, 0.72)
so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so); so.rotation_euler = Vector((0.4, 0.9, -0.5)).to_track_quat("-Z", "Y").to_euler()
area("fill1", (-0.3, -0.4, 2.7), (1.4, 1.0), 120); area("fill2", (0.3, -1.9, 2.7), (1.4, 1.0), 110)
area("window_s", (-1.0, Y0 - 0.6, 1.5), (3.0, 1.6), 260, (0.85, 0.92, 1.0), (math.pi / 2, 0, 0))
area("rim_green", (1.5, 0.9, 1.9), (0.6, 1.6), 70, (0.55, 0.85, 0.1), Vector((0.0, 0.7, 0.5)).to_track_quat("-Z", "Y").to_euler())
area("rim_cool", (-2.4, -3.2, 2.0), (1.2, 1.2), 110, (0.45, 0.62, 1.0), Vector((0.7, 0.7, -0.4)).to_track_quat("-Z", "Y").to_euler())
wd = bpy.data.worlds.new("w"); sc.world = wd; wd.use_nodes = True; nt = wd.node_tree; sky = nt.nodes.new("ShaderNodeTexSky")
try: sky.sun_elevation = math.radians(30); sky.sun_rotation = math.radians(110); sky.sun_disc = False
except Exception: pass
nt.links.new(sky.outputs["Color"], nt.nodes["Background"].inputs["Color"]); nt.nodes["Background"].inputs["Strength"].default_value = 0.3

# ---------------------------------------------------------------- cinematic camera director
cd = bpy.data.cameras.new("cam"); cd.sensor_width = 36; cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
cd.dof.use_dof = True
R = sc.render; R.engine = "CYCLES"; R.resolution_x, R.resolution_y, R.resolution_percentage = W, H, 100; R.image_settings.file_format = "PNG"
cy = sc.cycles; cy.samples = SPP; cy.use_denoising = True; cy.max_bounces = 7; cy.diffuse_bounces = 3; cy.glossy_bounces = 5; cy.transmission_bounces = 6; cy.transparent_max_bounces = 6
cy.caustics_reflective = False; cy.caustics_refractive = False; cy.sample_clamp_indirect = 10.0
try: cy.denoiser = "OPENIMAGEDENOISE"
except Exception: pass
pr = bpy.context.preferences.addons["cycles"].preferences
try:
    pr.compute_device_type = "METAL"; pr.get_devices()
    for dv in pr.devices: dv.use = True
    cy.device = "GPU"
except Exception as e: print("GPU not set:", e)
sc.view_settings.view_transform = "AgX"; sc.view_settings.exposure = -0.5
try: sc.view_settings.look = "High Contrast"
except Exception: pass
OBJ = {"green": "box_green_geom", "red1": "box_red_geom", "red2": "box_red2_geom", "bottle": "bottle_body", "plate": "plate_geom"}
SCHEDULE = json.load(open(SCHED)); STAT = D["status"]; NS = len(SCHEDULE)
def fwd(az, el): return Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
def wrap(x): return (x + math.pi) % (2 * math.pi) - math.pi
cur = None; look_s = None
def shot_for(ii, fi, pel):
    st = str(STAT[fi]); w = st.split()
    if len(w) >= 2 and w[0] in ("pick", "place") and w[1] in OBJ and OBJ[w[1]] in ANCH:
        o = Vector(P[fi, ANCH[OBJ[w[1]]]].tolist()) + Vector((0, 0, 0.06))
        if w[0] == "pick": return dict(look=o, dist=1.25, az=math.radians(205), el=math.radians(-17), lens=55, fs=4.5)
        return dict(look=o, dist=1.2, az=math.radians(68), el=math.radians(-20), lens=55, fs=4.5)
    if ii > NS - 70:      # closing orbit around table 2 with everything placed
        u = (ii - (NS - 70)) / 70.0
        return dict(look=Vector((0.25, -1.7, 0.84)), dist=2.3, az=math.radians(55 + 110 * u), el=math.radians(-14), lens=35, fs=5.0)
    return dict(look=pel, dist=3.2, az=math.radians(46 + 8 * math.sin(ii / 40.0)), el=math.radians(-15), lens=32, fs=40.0)
for ii in range(0, min(F1, NS)):
    fi = SCHEDULE[ii][0]
    pel = Vector((float(P[fi, ANCH[[g for g in ANCH if g.startswith("pelvis")][0]]][0]), float(P[fi, ANCH[[g for g in ANCH if g.startswith("pelvis")][0]]][1]), 0.9))
    look_s = pel if look_s is None else look_s + 0.15 * (pel - look_s)
    tg = shot_for(ii, fi, look_s if True else pel)
    if cur is None: cur = dict(tg)
    else:
        k_ = 0.12
        cur["look"] = cur["look"] + k_ * (tg["look"] - cur["look"]); cur["dist"] += k_ * (tg["dist"] - cur["dist"]); cur["az"] += k_ * wrap(tg["az"] - cur["az"])
        cur["el"] += k_ * (tg["el"] - cur["el"]); cur["lens"] += k_ * (tg["lens"] - cur["lens"]); cur["fs"] = math.exp(math.log(cur["fs"]) + k_ * (math.log(tg["fs"]) - math.log(cur["fs"])))
    if UE_DIR:
        f_ = fwd(cur["az"], cur["el"]); pos = cur["look"] - cur["dist"] * f_
        pos.x = min(max(pos.x, X0 + 0.3), X1 - 0.4); pos.y = min(max(pos.y, Y0 + 0.3), Y1 - 0.3); pos.z = min(max(pos.z, 0.35), 2.4)
        fb = (cur["look"] - pos).normalized(); ub = Vector((0, 0, 1)); rb = fb.cross(ub).normalized(); ub = rb.cross(fb)
        Rb = np.array([fb, -rb, ub]).T; w_, x_, y_, z_ = rot_of(Rb); pit, yaw, rol = rotator(w_, x_, y_, z_)
        DUMP.append([round(pos.x * 100, 2), round(-pos.y * 100, 2), round(pos.z * 100, 2), pit, yaw, rol, round(cur["lens"], 2), round((cur["look"] - pos).length * 100, 1), round(cur["fs"], 2)]); continue
    if ii < F0: continue
    for j, a in enumerate(anchors):
        a.location = Vector(P[fi, j].tolist()); a.rotation_quaternion = Matrix(M[fi, j].reshape(3, 3).tolist()).to_quaternion()
    f_ = fwd(cur["az"], cur["el"]); pos = cur["look"] - cur["dist"] * f_
    pos.x = min(max(pos.x, X0 + 0.3), X1 - 0.4); pos.y = min(max(pos.y, Y0 + 0.3), Y1 - 0.3); pos.z = min(max(pos.z, 0.35), 2.4)
    cam.location = pos; cam.rotation_euler = (cur["look"] - pos).to_track_quat("-Z", "Y").to_euler()
    cd.lens = cur["lens"]; cd.dof.focus_distance = max((cur["look"] - pos).length, 0.3); cd.dof.aperture_fstop = cur["fs"]
    sc.render.filepath = os.path.join(OUT, f"f{ii:05d}.png"); bpy.ops.render.render(write_still=True)
    print("done", ii, flush=True)
if UE_DIR:
    for k in range(1, len(DUMP)):
        for c in (3, 4, 5):
            a_, b_ = DUMP[k - 1][c], DUMP[k][c]
            while b_ - a_ > 180: b_ -= 360
            while b_ - a_ < -180: b_ += 360
            DUMP[k][c] = round(b_, 3)
    man = json.load(open(os.path.join(UE_DIR, 'manifest.json'))); man['cam'] = DUMP; json.dump(man, open(os.path.join(UE_DIR, 'manifest.json'), 'w'))
