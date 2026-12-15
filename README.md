# OmniHumanoid

Unitree G1 (MuJoCo Menagerie, BSD-3) in MuJoCo on Apple Silicon. **Simulation only.** Tactile/force readings are simulated contacts, not hardware. All numbers below were measured by the scripts in `scripts/`; raw outputs are in `results/`. See `docs/ARCHITECTURE.md`.

## What works (measured)
| Capability | Result | Evidence |
|---|---|---|
| Perception-driven pick-and-place (bottle→plate), clean | 30/30 | `results/pp_clean.json` |
| Ablation, 7 variants × 4 conditions × 30 seeds (840 episodes, 15 invalid sim blow-ups excluded) | table below | `results/ablation.json`, `ablation_raw.json` |
| Grasp outcome world model (5-net ensemble, 4,858 sim trials) | success AUC 0.915, knock AUC 0.962, Brier 0.140 vs 0.243 baseline | `results/worldmodel_outcome.json` |
| Grasp selection with world model (n=40) | 100% (Wilson 95%: 91–100%) vs random 30%; **nominal grasp also 100%** | `results/grasp_planning.json` |
| Multimodal fusion transformer (19.6 M params), open-loop action L1 | removing proprio doubles error (0.062→0.130); removing tactile/depth/vision ≈ no change | `results/fusion_ablation.json` |
| PPO walking (G1 legs, hands model, 18 M steps, sharpened velocity-tracking reward) | no falls; forward 0.2/0.3/0.45 m/s commanded → 0.15/0.21/0.33 achieved (~73%); turn 0.6 rad/s → 0.37; flat floor, 5 s windows | `runs/walker_track.zip` |
| **Mobile mission** (start 1.4 m away: walk around a crate → servo to the bottle → pick → carry across → place upright on a second table), 20 fresh seeds | **13/20 (65%, 95% CI 43–82%), 0 falls**; failures: 4 bottle tilted, 2 table-navigation timeouts, 1 pick. Median successful run 100 s of sim time | `results/mission_summary.json`, `results/mission.mp4` (seed 200, success) |
| Learned grasp policies, closed-loop pick (lift >5 cm), 20 random bottle poses, 1,000 noise-injected expert demos | scripted 20/20, **ACT 20/20, diffusion 20/20, BC 19/20** (Wilson 95% lower bound ≈0.76–0.84) | `results/policy_comparison_tactile_*.json` |
| BC with the contact-force input removed | 20/20 (so tactile input was not needed here) | `results/bc_no_tactile.json` |
| Dashboard (React/TS) + FastAPI/WebSocket backend, live telemetry | runs end-to-end; screenshot verified | `dashboard/` |
| visionOS app | builds, launches in Vision Pro simulator, connects to backend; immersive scene **not** verified | `visionos/` |

### Ablation (success rate %, n≈30 per cell; Wilson CIs in `results/ablation.json`)
| Variant | clean | nudged once | slippery+heavy | camera degraded |
|---|---|---|---|---|
| A open-loop scripted (no perception) | 30 | 17 | 21 | 30 |
| C perception + world model, no recovery | 90 | 0 | 46 | 27 |
| **E full (perception+WM+recovery)** | **100** | **80** | 55 | 20 |
| E without world model | 100 | 83 | 52 | 23 |
| E without recovery | 93 | 0 | 45 | 30 |
| E without tactile closing | 100 | 87 | 53 | 24 |
| E without depth (monocular) | 100 | 76 | 56 | 7 |

Reading it honestly:
- **Closed-loop recovery is the one component with a large measured effect** (nudge: 0%→80%).
- **The world model gives no measurable benefit** on this task: E with and without it are within noise, and the plain nominal grasp already succeeds. Its predictions are informative (AUC 0.92) but the task is not hard enough for them to matter yet.
- **Tactile feedback made no measurable difference** here (simulated, single object).
- Depth only matters under degraded vision (7% vs 20%).
- Every variant fails mostly under "camera degraded"; that failure mode is not solved.
- "Held-out environments" are not tested: all ablations use the kitchen scene with randomised object pose/mass/friction.

## What did not work / is incomplete
- **Correction to an earlier result:** I previously reported BC/ACT/diffusion failing closed-loop (0/4, 0/8). That was largely a bug in my evaluation loop (it only stopped once grip > 0.95, but the expert's final grip is ≈0.6, so the arm kept moving until IK diverged), not a policy failure. After the fix all three succeed. The policies are evaluated on the same scene and object-pose distribution as training, on lift only (not carry/place), n=20 each.
- **Fusion model is not deployed**; its numbers are open-loop action error only.
- **Walking** is slow and imprecise: ~70% command tracking, and below ~0.2 m/s commanded it marches in place (dead band), which the navigation works around with a minimum command. Only flat floor, short windows, no push-recovery or endurance tests; I have not verified feet step rather than slide.
- **Mobile mission is 65%, not reliable**: remaining failures are navigation timeouts near the second table (2/20), bottles that end tilted after placement (4/20, mostly a bottle gripped at a 10–16° tilt), and one missed pick. The mission was tuned on a first set of 20 seeds (55%) and the 65% above is on 20 different seeds I had not looked at. Three simulator/model choices made it work and should be known: (1) an elliptic friction cone with `impratio`=10 (the default soft pyramidal cone let a firmly gripped bottle creep ~2 mm/s out of the hand), (2) the walking reward was sharpened (standing still while commanded to walk used to score 70% of the tracking reward), (3) the safety workspace is now judged relative to the robot base, not the world origin. The ablation and pick-and-place results above were measured before these changes (and before the gentler place motion), so they were not re-run with them.
- Not built: latent dynamics transformer, online experience store / hard-example mining, speech (Whisper/TTS), left-arm / bimanual / drawer skills, held-out-environment evaluation, other four environments for manipulation (they compile and settle only), YOLO/SAM2/Depth-Anything perception (detector is HSV + depth), real datasets (EgoDex, Open-X).
- Heavy (>0.9 kg) squeezed objects make MuJoCo contacts blow up; those episodes are excluded and counted, not scored.
- Languages: the instruction parser is a rule-based grammar, not an LLM; it only emits symbolic skills, and the independent `SafetyMonitor` sits between every skill and the actuators.

## Run
```
uv venv --python 3.11 .venv && uv pip install -r requirements.txt
PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python scripts/run_episodes.py
PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python scripts/run_ablation.py --n 30 && .venv/bin/python scripts/summarize_ablation.py
PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python scripts/run_mission.py --policy runs/walker_final.zip --video results/mission.mp4
uvicorn omni.server.app:app --port 8000   # + cd dashboard && npm run dev
```
Licences: Menagerie G1 BSD-3-Clause (Unitree); DINOv2 weights Apache-2.0 (timm).

## Cycle-time work and photorealistic renders (2026-12)

- **Videos** (`media/`): `OMNIHUMANOID_UNREAL_NVIDIA_STYLE_1080p.mp4` (Unreal Engine 5.8, Lumen, 1080p, 16 temporal samples), a 720p version, and `MANUFACTURING_LINE_v6_fast.mp4` (plain MuJoCo replay of the same motions).
- **What the film shows:** three chained trips (bottle+plate, two red blocks, one green block; the blocks are drawn as glass jars, the physics is still 6 cm boxes). Total about 246 s of simulated time versus 282 s before. These come from small samples (8-24 runs per setting), best-of-N chain selection and hand-tuned drop offsets; VLA skills are used for the pairs only and the green block uses the expert controller. The plate standing on its tray rim survives the last trip in only about a third of runs.
- **Speed-ups** (`carry_pair.py --sp 1.6 --wt 0.6 --wfree 0.8 --wcarry 0.5 --stand_dx=-0.03`): green trip 71 s -> 57 s. A torso-twist variant (`--twist 1`) halves walking steps but delivered 7/12 and gave no time gain, so it is not used. Safety limits (pelvis height, COM error 0.15 m, wrist force 120 N) are unchanged.
- **Rendering pipeline:** `scripts/export_blender.py` + `scripts/blender_render2.py` (Blender Cycles; with `UE_EXPORT=dir` it exports FBX parts, a material manifest and per-frame poses/camera) -> `unreal/s1_import.py`, `s2_scene.py`, `s4_cfg.py` (content-only UE project, Movie Render Queue) -> `scripts/assemble_blender2.py`. Requires Blender 5.x, UE 5.8 and Xcode's Metal toolchain. Trained policies, recordings and UE content are not in this repo (retrain, or re-export).
- Simulation only. Tactile readings are simulated contacts.

## License

MIT for the code in this repository (see `LICENSE`). The Unitree G1 model files in `omni/assets/` keep their own licence (`omni/assets/LICENSE`, BSD-3 from MuJoCo Menagerie).
