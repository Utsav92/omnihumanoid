"""Training data for the skill-level VLA: (head image, prompt, robot pose) -> (which object goes in which hand, where each is).

The labels are the decisions of the scripted expert (scripts/carry_pair.py) at that state. Images are rendered from the approach pose
at the counter with random layouts, pair choices, robot poses and prompt wordings. Nothing here executes the carry, so thousands of samples are cheap;
whether the decisions lead to a delivered pair is measured separately by closed-loop runs (scripts/run_vla.py)."""
import sys, json, argparse, numpy as np, mujoco, cv2
from omni.sim.robot import G1Sim
from omni.sim.envs import ENVIRONMENTS
sys.path.insert(0, "scripts")
from carry_pair import make_layout_unambiguous, BODY, SLOT_X, SLOT_Y, PLATE_X

CLASSES = ["bottle", "red", "green", "plate"]
NAME = {"bottle": ["blue bottle", "bottle", "water bottle"], "red": ["red cube", "red block", "red box"], "green": ["green cube", "green block", "green box"], "plate": ["white plate", "plate", "dish"]}
TEMPLATES = ["pick up the {a} and the {b}", "carry the {a} and the {b} to the other table", "bring the {a} and the {b} to table two", "take the {a} and the {b} and leave both on the other table",
             "grab the {a} and the {b}, walk to the second table and put them down", "move the {a} and the {b} to the other table", "i want the {a} and the {b} on the other table"]
PAIR_TYPES = [("bottle", "red"), ("bottle", "green"), ("red", "red"), ("red", "green"), ("plate", "bottle"), ("plate", "red"), ("plate", "green")]
OBJ_OF = {"bottle": "bottle", "green": "green", "plate": "plate"}


def prompt_for(types, rng):
    a, b = types
    if a == b == "red" and rng.random() < 0.5: return rng.choice(["pick up both red cubes", "carry the two red cubes to the other table", "take both red blocks to table two", "bring both red cubes to the second table"])
    if rng.random() < 0.5: a, b = b, a
    return rng.choice(TEMPLATES).format(a=rng.choice(NAME[a]), b=rng.choice(NAME[b]))


TABLE0 = np.array([0.25, -1.70]); DROP_REL = {"right": np.array([-0.19, 0.19]), "left": np.array([0.05, 0.19])}      # where each hand sets its object down, relative to the middle of table 2
DROP_PROMPTS = ["leave both on the other table", "put them down on table two", "set both down on the second table", "drop both items on the other table"]


def make_drop(a, s, rng):
    """Placing: the robot is at table 2, the head camera sees the table (which is at a slightly different place each time); the labels are where the right and the left hand put their object down."""
    tid = s.m.body("table").id; imgs, poses, prompts, labels = [], [], [], []
    for i in range(a.n):
        t = TABLE0 + rng.uniform(-0.06, 0.06, 2); s.m.body_pos[tid][:2] = t
        px, py, pyaw = rng.uniform(0.0, 0.25), rng.uniform(-1.35, -1.15), -np.pi / 2 + rng.uniform(-0.15, 0.15)
        s.d.qpos[0], s.d.qpos[1] = px, py; s.d.qpos[3:7] = [np.cos(pyaw / 2), 0, 0, np.sin(pyaw / 2)]; mujoco.mj_forward(s.m, s.d)
        imgs.append(s.render("head_rgb")[110:]); poses.append([px, py, pyaw]); prompts.append(rng.choice(DROP_PROMPTS))
        labels.append([0, 0, *(t + DROP_REL["right"]), *(t + DROP_REL["left"])])
        if (i + 1) % 500 == 0: print(i + 1, "samples", flush=True)
    np.savez_compressed(a.out, images=np.array(imgs, np.uint8), poses=np.array(poses, np.float32), prompts=np.array(prompts), labels=np.array(labels, np.float32))
    cv2.imwrite("/tmp/vla_drop_sample.png", np.hstack([imgs[0][:, :, ::-1], imgs[1][:, :, ::-1], imgs[2][:, :, ::-1]])); print(prompts[:2], np.round(labels[:2], 2).tolist())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=6000); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="runs/vla_data.npz"); ap.add_argument("--drop", action="store_true")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    s = G1Sim(ENVIRONMENTS["kitchen_task2"], render_hw=(240, 320)); s.reset()
    imgs, poses, prompts, labels = [], [], [], []
    if a.drop: return make_drop(a, s, rng)
    free = {n: s.d.joint(f"{BODY[n]}_free") for n in BODY if n != "plate"}
    for i in range(a.n):
        types = PAIR_TYPES[rng.integers(len(PAIR_TYPES))]
        pair = []
        for t in types:
            pair.append("red1" if t == "red" and "red1" not in pair else ("red2" if t == "red" else OBJ_OF[t]))
        slots = make_layout_unambiguous(tuple(pair), rng); where = {}
        for n, sl in slots.items():
            if n == "plate": where[n] = np.array([PLATE_X, SLOT_Y[sl]]); continue
            xy = np.array([SLOT_X + rng.uniform(-0.02, 0.02), SLOT_Y[sl] + rng.uniform(-0.02, 0.02)]); where[n] = xy
            j = free[n]; j.qpos[:2] = xy; j.qpos[2] = 0.785 if n == "bottle" else 0.73; j.qpos[3:7] = [1, 0, 0, 0]
        # which hand: plate left, bottle right, otherwise by y
        if "plate" in pair: left, right = "plate", [n for n in pair if n != "plate"][0]
        elif "bottle" in pair: right, left = "bottle", [n for n in pair if n != "bottle"][0]
        else: right, left = sorted(pair, key=lambda n: where[n][1])
        cls = lambda n: "red" if n.startswith("red") else n
        px, py, pyaw = rng.uniform(-0.75, -0.35), rng.uniform(-0.2, 0.45), rng.uniform(-0.2, 0.2)
        s.d.qpos[0], s.d.qpos[1] = px, py; s.d.qpos[3:7] = [np.cos(pyaw / 2), 0, 0, np.sin(pyaw / 2)]; mujoco.mj_forward(s.m, s.d)
        img = s.render("head_rgb")[70:200]          # the band of the image that holds the counter
        imgs.append(img); poses.append([px, py, pyaw]); prompts.append(prompt_for(types, rng))
        labels.append([CLASSES.index(cls(right)), CLASSES.index(cls(left)), *where[right], *where[left]])
        if (i + 1) % 500 == 0: print(i + 1, "samples", flush=True)
    np.savez_compressed(a.out, images=np.array(imgs, np.uint8), poses=np.array(poses, np.float32), prompts=np.array(prompts), labels=np.array(labels, np.float32))
    cv2.imwrite("/tmp/vla_sample.png", np.hstack([imgs[0][:, :, ::-1], imgs[1][:, :, ::-1], imgs[2][:, :, ::-1]])); print(prompts[:3], np.round(labels[:3], 2).tolist())


if __name__ == "__main__":
    main()
