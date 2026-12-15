# OmniHumanoid architecture

Simulation only. Robot: Unitree G1 (29-DoF body + 3-finger hands) from MuJoCo Menagerie (BSD-3-Clause). Physics: MuJoCo 3.

```
 speech/text ──► language parser ──► task graph (preconditions · success · failure · recovery · timeout)
                                        │                         ▲
 head RGB-D ─► perception ─► spatial memory ─► scene graph        │ events
 tactile/F-T ─┐                │                                  │
 proprio/IMU ─┴─► world model ─┴─► grasp selection (MPC over candidates, ensemble uncertainty)
                                        │
                  skill layer: navigate · reach · pick · place   (IK + contact-force feedback)
                                        │  proposed joint targets
                         ┌──────────────▼──────────────┐
                         │ safety monitor (independent) │  limits · slew · force · fall · balance · workspace · E-stop
                         └──────────────┬──────────────┘
                 legs: PPO walking policy | standing: ankle-strategy balancer      arms/waist: IK
```

## Modules (all executed code)
| Module | Path | Method |
|---|---|---|
| Scene/sensors | omni/sim | MjSpec; head+stereo+wrist cams, IMU, wrist F/T, foot touch; 5 environments |
| Balance | omni/control/balance.py | whole-body COM feedback to ankle pitch/roll |
| IK | omni/control/ik.py | damped least squares, posture prior, joint-limit clamp, waist cost |
| Locomotion | omni/rl/walk_env.py, scripts/train_walk.py | PPO (SB3), velocity commands, gait clock, pushes, domain randomisation |
| Navigation | omni/nav, omni/memory | A* on collision-geometry occupancy grid; replanning |
| Perception | omni/perception | HSV segmentation + depth back-projection (or monocular plane intersection) |
| Spatial memory | omni/memory/spatial.py | object records, history, relations, moved-object log |
| Language | omni/language/parser.py | deterministic grammar (no LLM); emits symbolic skills only |
| Skills | omni/skills/manipulation.py | contact-force-driven grip closure; tactile = simulated MuJoCo contacts |
| Safety | omni/safety/validator.py | independent of every policy |
| World model | omni/worldmodel/outcome.py | 5-model ensemble: (object pose, grasp offset) -> success/knock/force/slip |
| Recovery | omni/recovery/agent.py | classify -> candidates -> world-model scoring -> bounded retry |
| Policies | omni/policies | BC, ACT, diffusion (chunked), 19.6 M-param multimodal fusion transformer |
| Server | omni/server/app.py | FastAPI + WebSocket, real telemetry |
| Dashboard | dashboard/ | React + TypeScript |
| visionOS | visionos/ | SwiftUI + RealityKit; simulated hand input in Simulator |

## Honest limits
- Tactile, force, microphone-free: all simulated; not hardware measurements.
- Perception is classical colour segmentation, not YOLO/SAM2.
- The language parser is rule-based.
- Evaluation scenes are randomised but share the same kitchen geometry; "held-out environment" generalisation is not demonstrated.
