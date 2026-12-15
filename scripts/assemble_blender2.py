"""frames (blender_render2.py) + schedule -> NVIDIA-style product film: title card, lower-third HUD (step chip, task, sim clock, playback speed), end card. H.264."""
import sys, os, json, subprocess, numpy as np, cv2
anim, frames, sched, out = sys.argv[1:5]; FF = "/Users/utsav/.local/bin/ffmpeg"; FPS = 30
D = np.load(anim, allow_pickle=True); trip, t, status = D["trip"], D["t"], D["status"]; S = json.load(open(sched))
dt = float(np.median(np.diff(t[:200])))
W, H = int(os.environ.get("VW", 1280)), int(os.environ.get("VH", 720)); SC = W / 1280.0; G = (0, 185, 118); WH = (245, 245, 245); GR = (150, 150, 150)   # BGR of #76B900
TITLE = ["BOTTLE + PLATE", "TWO RED CUBES", "GREEN CUBE"]
tmp = out + ".tmp.mp4"; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
def put(f, tx, xy, sc, col, th=1): cv2.putText(f, tx, (int(xy[0] * SC), int(xy[1] * SC) if xy[1] < 400 else H - int((720 - xy[1]) * SC)) if False else (int(xy[0] * SC), int(xy[1] * SC) if xy[1] < 400 else int(H - (720 - xy[1]) * SC)), cv2.FONT_HERSHEY_DUPLEX, sc * SC, col, max(1, int(round(th * SC))), cv2.LINE_AA)
def card(lines, secs, accent=True):
    for k in range(int(FPS * secs)):
        f = np.full((H, W, 3), 14, np.uint8)
        for y in range(H): f[y] = np.clip(14 + 10 * y / H, 0, 255)
        a = min(1.0, k / 12, (FPS * secs - k) / 12)
        if accent: cv2.rectangle(f, (int(70 * SC), int(210 * SC)), (int(78 * SC), int((210 + 55 * len(lines)) * SC)), G, -1)
        y = 250
        for tx, sc, col in lines:
            put(f, tx, (100, y), sc, tuple(int(c * a) for c in col), 2 if sc > 1 else 1); y += int(52 * sc + 22)
        vw.write(f)
card([("OMNIHUMANOID", 1.9, WH), ("UNITREE G1  /  AUTONOMOUS KITCHEN LINE", 0.95, G), ("", 0.4, GR), ("Physics: MuJoCo   Render: path-traced, Blender Cycles   Policy: PPO walker + VLA skills", 0.62, GR), ("Simulation only. Every pose is the recorded physics run.", 0.62, GR)], 5)
n = 0; last = {}
for ii, (fi, step) in enumerate(S):
    p = os.path.join(frames, f"f{ii:05d}.png")
    if not os.path.exists(p): break
    f = cv2.imread(p); ov = f.copy(); cv2.rectangle(ov, (0, H - int(74 * SC)), (W, H), (12, 12, 12), -1); f = cv2.addWeighted(ov, 0.72, f, 0.28, 0)
    cv2.rectangle(f, (0, H - int(74 * SC)), (int(7 * SC), H), G, -1)
    st = str(status[fi]); sp = step * dt * FPS
    put(f, f"STEP {trip[fi] + 1} / 3", (26, H - 46), 0.55, G, 1); put(f, TITLE[trip[fi]], (26, H - 18), 0.8, WH, 1)
    put(f, st.upper()[:46], (330, H - 46), 0.55, GR, 1)
    put(f, f"SIM {t[fi]:6.1f} s", (330, H - 18), 0.8, WH, 1)
    put(f, f"{sp:.0f}x", (W - 120, H - 18), 0.9, G, 1); put(f, "PLAYBACK", (W - 130, H - 46), 0.5, GR, 1)
    k = min(ii, len(S) - 1 - ii, 10) / 10.0
    if k < 1: f = (f * k).astype(np.uint8)
    vw.write(f); n += 1
card([("ALL FIVE OBJECTS DELIVERED", 1.5, WH), ("Bottle upright in its holder   /   plate standing in its tray   /   three cubes apart", 0.7, G), ("", 0.4, GR), ("Cycle: 246 s of simulated time over three chained trips.", 0.62, GR), ("Small samples, hand-tuned drop offsets, VLA for pairs only; see README.", 0.62, GR)], 6)
vw.release()
subprocess.run([FF, "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "slow", out]); os.remove(tmp); print("frames", n)
