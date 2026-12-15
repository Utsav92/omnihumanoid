"""Frames from blender_render.py -> captions (step, time, what the robot is doing) + title and end cards -> one H.264 video."""
import sys, os, subprocess, numpy as np, cv2
anim, frames, out = sys.argv[1:4]; FF = "/Users/utsav/.local/bin/ffmpeg"
D = np.load(anim, allow_pickle=True); trip, t, status = D["trip"], D["t"], D["status"]
LAB = ["Step 1 of 3 - bottle + plate", "Step 2 of 3 - two red cubes", "Step 3 of 3 - green cube"]
W, H = 1280, 720; tmp = out + ".tmp.mp4"
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
def card(lines, secs):
    f = np.full((H, W, 3), 22, np.uint8); y = 240
    for tx, sc, col in lines: cv2.putText(f, tx, (60, y), 0, sc, col, 2 if sc < 1 else 3, cv2.LINE_AA); y += int(60 * sc + 28)
    for _ in range(25 * secs): vw.write(f)
Wh, Gr = (255, 255, 255), (170, 170, 170)
card([("Unitree G1 - moving 5 objects to the other table", 1.3, Wh), ("Photorealistic render of the simulated run: kitchen and house, path-traced in Blender.", 0.78, Gr), ("Every motion is the MuJoCo recording; the physics is unchanged. One session, three steps, 3x playback.", 0.72, Gr), ("Plate in a tray and bottle in a holder on table 2; walking up to 0.8 m/s, arms 30% faster.", 0.72, Gr)], 5)
n = 0
for i in range(len(t)):
    p = os.path.join(frames, f"f{i:05d}.png")
    if not os.path.exists(p): break
    f = cv2.imread(p); cv2.rectangle(f, (0, 0), (W, 40), (0, 0, 0), -1)
    cv2.putText(f, f"{LAB[trip[i]]}   t={t[i]:5.1f}s   {status[i]}", (12, 28), 0, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(f, "3x speed", (W - 130, 28), 0, 0.7, (80, 255, 80), 2, cv2.LINE_AA); vw.write(f); n += 1
card([("All 5 objects are on table 2", 1.4, Wh), ("bottle upright in its holder, plate standing in its tray, three cubes apart", 0.8, Gr), ("Rendered with Blender Cycles (path tracing, global illumination, physically based materials).", 0.7, Gr)], 6)
vw.release()
subprocess.run([FF, "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "slow", out]); os.remove(tmp); print("frames", n)
