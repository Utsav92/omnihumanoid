"""Everything the walking policy's training environment and its runtime must agree on."""
from __future__ import annotations
import numpy as np

LEG = 12
DT = 0.02                      # policy at 50 Hz (10 physics steps of 2 ms)
PERIOD = 0.9                   # one full gait cycle: two steps
STANCE = 0.6                   # fraction of the cycle a foot is on the ground (double support as in human walking)
ACT_SCALE = 0.35
SMOOTH = 0.6                   # low-pass on the policy output: share of the new action
CLEARANCE = 0.08               # swing foot lift, metres
ANKLE_H = 0.035                # ankle body height with the foot flat
# leg PD gains while walking (hip pitch/roll/yaw, knee, ankle pitch/roll); the model's kp=500 rings on every change
KP = np.array([100, 100, 100, 150, 40, 40] * 2, float)
KD = np.array([4, 4, 3, 6, 2, 2] * 2, float)
# slightly bent-knee posture the gait is centred on
CROUCH = np.array([-0.20, 0, 0, 0.42, -0.23, 0] * 2, float)
import os
VMAX, VYMAX, WMAX = float(os.environ.get("OMNI_VMAX", 1.0)), 0.3, 0.8


def period(cmd):
    """Gait cycle length: slower steps at low speed, quicker at high speed, as in human walking (about 80 steps/min at 0.4 m/s, 110 at 1 m/s). A fixed 0.9 s cycle made the robot shuffle at 135 steps/min."""
    return float(np.clip(1.5 - 0.45 * abs(cmd[0]), 1.05, 1.5))

def moving(cmd): return bool(np.linalg.norm(cmd) > 0.04)

def leg_phases(phase): return np.array([phase, (phase + 0.5) % 1.0])     # left, right

def observation(d, pel, cmd, phase, qj, qd, last_a):
    R = d.xmat[pel].reshape(3, 3)
    ph = 2 * np.pi * phase
    clock = [np.sin(ph), np.cos(ph)] if moving(cmd) else [0.0, 0.0]        # no clock = stand still
    return np.concatenate([R.T @ d.qvel[:3] * 2.0, d.qvel[3:6] * 0.25, R.T @ np.array([0, 0, -1.0]),
                           cmd * [2, 2, 1.0], qj, qd * 0.05, last_a, clock]).astype(np.float32)

N_OBS = 3 + 3 + 3 + 3 + LEG * 3 + 2

def arm_swing(cmd, phase):
    """Shoulder pitch offsets (left, right): each arm goes forward with the opposite leg."""
    amp = 0.35 * float(np.clip(cmd[0] / 0.8, -1, 1)) if moving(cmd) else 0.0
    c = np.cos(2 * np.pi * phase)
    return amp * c, -amp * c           # positive shoulder pitch moves the arm backwards; left leg leads at phase 0

def set_leg_gains(m, kp, kd):
    m.actuator_gainprm[:LEG, 0] = kp; m.actuator_biasprm[:LEG, 1] = -kp; m.actuator_biasprm[:LEG, 2] = -kd
