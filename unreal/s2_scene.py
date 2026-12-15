import unreal, json, os, math, time
H = os.path.expanduser("~/OmniHumanoidUE"); man = json.load(open(H + "/Source_export/manifest.json")); NF = man["frames"]
ELL = unreal.EditorLevelLibrary; eal = unreal.EditorAssetLibrary; at = unreal.AssetToolsHelpers.get_asset_tools()
LT = json.load(open(H + "/Scripts/lights.json")) if os.path.exists(H + "/Scripts/lights.json") else {}
def clean(n): return "".join(c if c.isalnum() else "_" for c in n)
if eal.does_asset_exist("/Game/Kitchen"): eal.delete_asset("/Game/Kitchen")
if eal.does_asset_exist("/Game/KitchenSeq"): eal.delete_asset("/Game/KitchenSeq")
ELL.new_level("/Game/Kitchen")
for a in ELL.get_all_level_actors():
    if a.get_class().get_name() in ("StaticMeshActor", "DirectionalLight", "SkyLight", "SkyAtmosphere", "ExponentialHeightFog", "PostProcessVolume", "RectLight", "CineCameraActor", "AtmosphericFog", "VolumetricCloud"): a.destroy_actor()
V = unreal.Vector; R = unreal.Rotator
def sp(o, **kw):
    for k, v in kw.items():
        try: o.set_editor_property(k, v)
        except Exception as e: unreal.log_warning("prop %s: %s" % (k, str(e)[:90]))
def spawn(cls, loc=(0, 0, 0), rot=(0, 0, 0)): return ELL.spawn_actor_from_class(cls, V(*loc), R(*rot))
def look(frm, to): return unreal.MathLibrary.find_look_at_rotation(V(*frm), V(*to))
def mesh_actor(label, sm, movable):
    a = spawn(unreal.StaticMeshActor); a.set_actor_label(label); c = a.static_mesh_component; c.set_static_mesh(sm)
    if movable: c.set_mobility(unreal.ComponentMobility.MOVABLE)
    c.set_cast_shadow(True); return a
# ---- geometry
for k in range(len(man["static"])): mesh_actor("room%d" % k, unreal.load_asset("/Game/Meshes/S_ROOM%d" % k), False)
actors = {}
for k, nm in enumerate(man["names"]):
    f = man["anchors"].get(nm)
    if not f: continue
    a = mesh_actor(nm, unreal.load_asset("/Game/Meshes/S_" + clean(nm)), True); actors[nm] = (a, k)
    p = man["pose"][0][k]; a.set_actor_location(V(p[0], p[1], p[2]), False, False); a.set_actor_rotation(R(roll=p[5], pitch=p[3], yaw=p[4]), False)
# ---- lighting (Lumen + virtual shadow maps)
sun = spawn(unreal.DirectionalLight, (0, 0, 500), (0, 0, 0)); sun.set_actor_rotation(look((0, 0, 0), (0.4, -0.9, -0.5)), False); sc = sun.get_component_by_class(unreal.DirectionalLightComponent)
sp(sc, intensity=LT.get("sun", 9.0), light_color=unreal.Color(255, 238, 220, 255), atmosphere_sun_light=True, light_source_angle=1.0)
spawn(unreal.SkyAtmosphere); sk = spawn(unreal.SkyLight); skc = sk.get_component_by_class(unreal.SkyLightComponent); sp(skc, real_time_capture=True, intensity=LT.get("sky", 1.2))
fg = spawn(unreal.ExponentialHeightFog); sp(fg.get_component_by_class(unreal.ExponentialHeightFogComponent), fog_density=0.002)
def rect(name, loc, tgt, w, h, inten, col):
    l = spawn(unreal.RectLight, loc); l.set_actor_label(name); l.set_actor_rotation(look(loc, tgt), False); c = l.get_component_by_class(unreal.RectLightComponent)
    sp(c, source_width=w, source_height=h, intensity=inten, light_color=unreal.Color(*col, 255), attenuation_radius=1200.0, cast_shadows=True)
K = LT.get("rect", 60.0)
rect("fill1", (-30, 40, 270), (-30, 40, 0), 140, 100, 1.0 * K, (255, 245, 230)); rect("fill2", (30, 190, 270), (30, 190, 0), 140, 100, 0.9 * K, (255, 245, 230))
rect("window_s", (-100, 480, 150), (-100, -400, 100), 300, 160, 2.2 * K, (217, 235, 255)); rect("rim_green", (150, -90, 190), (150, -160, 240), 60, 160, 0.12 * K, (140, 217, 25)); rect("rim_cool", (-240, 320, 200), (-100, 180, 120), 120, 120, 1.0 * K, (115, 158, 255))
pp = spawn(unreal.PostProcessVolume); pp.set_editor_property("unbound", True); s_ = pp.settings
def ov(k, v): s_.set_editor_property(k, v); s_.set_editor_property("override_" + k, True) if False else None
for k, v in (("auto_exposure_method", unreal.AutoExposureMethod.AEM_HISTOGRAM), ("auto_exposure_min_brightness", LT.get("ev", 7.0)), ("auto_exposure_max_brightness", LT.get("ev", 7.0)), ("motion_blur_amount", 0.0), ("bloom_intensity", 0.5), ("vignette_intensity", 0.45), ("film_grain_intensity", 0.05), ("dynamic_global_illumination_method", unreal.DynamicGlobalIlluminationMethod.LUMEN), ("reflection_method", unreal.ReflectionMethod.LUMEN), ("lumen_scene_lighting_quality", 4.0), ("lumen_final_gather_quality", 4.0), ("lumen_reflection_quality", 4.0), ("lumen_scene_detail", 4.0), ("lumen_max_reflection_bounces", 3), ("screen_space_reflection_quality", 100.0), ("ambient_occlusion_intensity", 0.6), ("bloom_intensity", 0.7)):
    try: s_.set_editor_property(k, v); s_.set_editor_property("override_" + k, True)
    except Exception as e: unreal.log_warning("pp %s: %s" % (k, e))
pp.settings = s_
# ---- camera
cam = spawn(unreal.CineCameraActor); cam.set_actor_label("FilmCam"); cc = cam.get_cine_camera_component(); fb = cc.filmback; fb.sensor_width = 36.0; fb.sensor_height = 20.25; cc.set_editor_property("filmback", fb)
fs = cc.focus_settings; fs.focus_method = unreal.CameraFocusMethod.MANUAL; cc.set_editor_property("focus_settings", fs)
# ---- sequence
seq = at.create_asset("KitchenSeq", "/Game", unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
seq.set_display_rate(unreal.FrameRate(30, 1)); seq.set_playback_start(0); seq.set_playback_end(NF)
LIN = unreal.MovieSceneKeyInterpolation.LINEAR
def key_track(binding, rows):
    """rows: list per frame of [x,y,z,pitch,yaw,roll]"""
    tr = binding.add_track(unreal.MovieScene3DTransformTrack); sec = tr.add_section(); sec.set_range(0, NF); ch = sec.get_all_channels()
    order = [0, 1, 2, 5, 3, 4]      # location x y z, rotation x=roll y=pitch z=yaw
    for ci, src in enumerate(order):
        vals = [r[src] for r in rows]
        if max(vals) - min(vals) < 1e-3: ch[ci].add_key(unreal.FrameNumber(0), float(vals[0])); continue
        for f, v in enumerate(vals): ch[ci].add_key(unreal.FrameNumber(f), float(v), 0.0, unreal.MovieSceneTimeUnit.DISPLAY_RATE, LIN)
    for ci in (6, 7, 8): ch[ci].add_key(unreal.FrameNumber(0), 1.0)
t0 = time.time()
for nm, (a, k) in actors.items(): key_track(seq.add_possessable(a), [man["pose"][f][k] for f in range(NF)])
unreal.log("KEYED actors %.1fs" % (time.time() - t0))
cb = seq.add_possessable(cam); key_track(cb, [c[:6] for c in man["cam"]])
ccb = seq.add_possessable(cc)
for prop, idx, scale in (("CurrentFocalLength", 6, 1.0), ("CurrentAperture", 8, 1.0)):
    try:
        ft = ccb.add_track(unreal.MovieSceneFloatTrack); ft.set_property_name_and_path(prop, prop); sec = ft.add_section(); sec.set_range(0, NF); ch = sec.get_all_channels()[0]
        for f in range(NF): ch.add_key(unreal.FrameNumber(f), float(man["cam"][f][idx] * scale), 0.0, unreal.MovieSceneTimeUnit.DISPLAY_RATE, LIN)
    except Exception as e: unreal.log_warning("camtrack %s: %s" % (prop, e))
try:
    ft = ccb.add_track(unreal.MovieSceneFloatTrack); ft.set_property_name_and_path("ManualFocusDistance", "FocusSettings.ManualFocusDistance"); sec = ft.add_section(); sec.set_range(0, NF); ch = sec.get_all_channels()[0]
    for f in range(NF): ch.add_key(unreal.FrameNumber(f), float(man["cam"][f][7]), 0.0, unreal.MovieSceneTimeUnit.DISPLAY_RATE, LIN)
except Exception as e: unreal.log_warning("focus track: %s" % e)
cut = seq.add_track(unreal.MovieSceneCameraCutTrack); cs = cut.add_section(); cs.set_range(0, NF); cs.set_camera_binding_id(unreal.MovieSceneSequenceExtensions.get_binding_id(seq, cb))
eal.save_loaded_asset(seq); ELL.save_current_level()
unreal.log("SCENE DONE actors=%d frames=%d keyed in %.1fs" % (len(actors), NF, time.time() - t0))
