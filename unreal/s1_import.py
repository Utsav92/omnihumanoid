import unreal, json, os, math
H = os.path.expanduser("~/OmniHumanoidUE"); SRC = H + "/Source_export"; man = json.load(open(SRC + "/manifest.json"))
at = unreal.AssetToolsHelpers.get_asset_tools(); eal = unreal.EditorAssetLibrary; mel = unreal.MaterialEditingLibrary
for d in ("/Game/Meshes", "/Game/Mats", "/Game/Tex"):
    if not eal.does_directory_exist(d): eal.make_directory(d)
def clean(n): return "".join(c if c.isalnum() else "_" for c in n)

# ---- textures
TEXS = {}
for tex in {m["tex"] for m in man["materials"].values() if m.get("tex")}:
    t = unreal.AssetImportTask(); t.filename = os.path.join(man["tex_dir"], tex); t.destination_path = "/Game/Tex"; t.destination_name = clean(tex.split(".")[0]); t.automated = True; t.replace_existing = True; t.save = False
    at.import_asset_tasks([t]); TEXS[tex] = unreal.load_asset("/Game/Tex/" + clean(tex.split(".")[0])); eal.save_loaded_asset(TEXS[tex])

# ---- materials
def ce(m, cls, x, y): return mel.create_material_expression(m, cls, x, y)
def cst(m, v, x, y):
    n = ce(m, unreal.MaterialExpressionConstant3Vector, x, y); n.set_editor_property("constant", unreal.LinearColor(v[0], v[1], v[2], 1)); return n
def sca(m, v, x, y):
    n = ce(m, unreal.MaterialExpressionConstant, x, y); n.set_editor_property("r", float(v)); return n
def lin(c): return [max(0.0, x) ** 1.0 for x in c]   # blender colour inputs are scene-linear already
MATS = {}
for name, p in man["materials"].items():
    mp = "/Game/Mats/M_" + clean(name)
    if eal.does_asset_exist(mp): eal.delete_asset(mp)
    m = at.create_asset("M_" + clean(name), "/Game/Mats", unreal.Material, unreal.MaterialFactoryNew())
    if p.get("kind") == "granite":
        pos = ce(m, unreal.MaterialExpressionWorldPosition, -1400, 0)
        mul = ce(m, unreal.MaterialExpressionMultiply, -1200, 0); k = sca(m, p["scale"] / 100.0 * 4.0, -1400, 200); mel.connect_material_expressions(pos, "", mul, "A"); mel.connect_material_expressions(k, "", mul, "B")
        nz = ce(m, unreal.MaterialExpressionNoise, -1000, 0); nz.set_editor_property("scale", 1.0); nz.set_editor_property("levels", 3); nz.set_editor_property("quality", 1); nz.set_editor_property("turbulence", True); nz.set_editor_property("noise_function", unreal.NoiseFunction.NOISEFUNCTION_GRADIENT_ALU)
        mel.connect_material_expressions(mul, "", nz, "Position")
        a = ce(m, unreal.MaterialExpressionSaturate, -600, 0); mm = ce(m, unreal.MaterialExpressionMultiply, -800, 0); mm.set_editor_property("const_b", 9.0)
        sb = ce(m, unreal.MaterialExpressionSubtract, -700, 0); sb.set_editor_property("const_b", 0.55)
        mel.connect_material_expressions(nz, "", sb, "A"); mel.connect_material_expressions(sb, "", mm, "A"); mel.connect_material_expressions(mm, "", a, "")
        lp = ce(m, unreal.MaterialExpressionLinearInterpolate, -400, 0); mel.connect_material_expressions(cst(m, p["base"], -700, 250), "", lp, "A"); mel.connect_material_expressions(cst(m, p["speck"], -700, 350), "", lp, "B"); mel.connect_material_expressions(a, "", lp, "Alpha")
        mel.connect_material_property(lp, "", unreal.MaterialProperty.MP_BASE_COLOR); mel.connect_material_property(sca(m, 0.06, -400, 300), "", unreal.MaterialProperty.MP_ROUGHNESS)
    else:
        if p.get("tex"):
            tn = ce(m, unreal.MaterialExpressionTextureSample, -800, 0); tn.set_editor_property("texture", TEXS[p["tex"]]); base = tn
            if p.get("tint"):
                mm = ce(m, unreal.MaterialExpressionMultiply, -500, 0); mel.connect_material_expressions(tn, "RGB", mm, "A"); mel.connect_material_expressions(cst(m, p["tint"], -700, 200), "", mm, "B"); mel.connect_material_property(mm, "", unreal.MaterialProperty.MP_BASE_COLOR)
            else: mel.connect_material_property(tn, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
        else: mel.connect_material_property(cst(m, p["color"], -600, 0), "", unreal.MaterialProperty.MP_BASE_COLOR)
        mel.connect_material_property(sca(m, (min(p["rough"], 0.1) if p.get("coat", 0) > 0.6 and p["metal"] < 0.5 else p["rough"]), -600, 150), "", unreal.MaterialProperty.MP_ROUGHNESS); mel.connect_material_property(sca(m, p["metal"], -600, 250), "", unreal.MaterialProperty.MP_METALLIC)
        if p.get("emit"):
            e = p["emit"]; mm = ce(m, unreal.MaterialExpressionMultiply, -400, 500); mel.connect_material_expressions(cst(m, e[:3], -700, 500), "", mm, "A"); mm.set_editor_property("const_b", float(e[3]) * 0.6); mel.connect_material_property(mm, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        if p.get("trans", 0) > 0.5:
            m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT); mel.connect_material_property(sca(m, 0.28, -600, 600), "", unreal.MaterialProperty.MP_OPACITY)
            m.set_editor_property("translucency_lighting_mode", unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
    m.set_editor_property("two_sided", True)
    mel.recompile_material(m); MATS[name] = m
unreal.log("MATS %d TEX %d" % (len(MATS), len(TEXS)))

# ---- meshes
def fbx(path, name):
    t = unreal.AssetImportTask(); t.filename = path; t.destination_path = "/Game/Meshes"; t.destination_name = name; t.automated = True; t.replace_existing = True; t.save = False
    o = unreal.FbxImportUI(); o.set_editor_property("import_mesh", True); o.set_editor_property("import_as_skeletal", False); o.set_editor_property("import_materials", False); o.set_editor_property("import_textures", False); o.set_editor_property("import_animations", False)
    o.set_editor_property("automated_import_should_detect_type", False); o.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_STATIC_MESH)
    d = o.static_mesh_import_data
    for k_, v_ in (("combine_meshes", True), ("auto_generate_collision", False), ("generate_lightmaps", False), ("build_nanite", False), ("remove_degenerates", False)):
        try: d.set_editor_property(k_, v_)
        except Exception as e_: unreal.log_warning("opt " + k_ + " skipped")
    t.options = o; at.import_asset_tasks([t]); return unreal.load_asset("/Game/Meshes/" + name)
files = dict(man["anchors"]); 
for k, f in enumerate(man["static"]): files["ROOM%d" % k] = f
bad = 0
for nm, f in files.items():
    sm = fbx(SRC + "/" + f, "S_" + clean(nm))
    if sm is None: bad += 1; unreal.log_error("IMPORT FAIL " + nm); continue
    sm.set_editor_property("nanite_settings", unreal.MeshNaniteSettings(enabled=False)) if False else None
    for i, sl in enumerate(sm.static_materials):
        mn = str(sl.material_slot_name); mm = MATS.get(mn) or MATS.get(mn.rsplit(".", 1)[0])
        if mm is None: unreal.log_warning("no material for slot %s in %s" % (mn, nm)); continue
        sm.set_material(i, mm)
    eal.save_loaded_asset(sm)
unreal.log("IMPORTED %d failed %d" % (len(files), bad))
for m in MATS.values(): eal.save_loaded_asset(m)
