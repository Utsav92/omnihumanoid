"""Mirror-symmetric actor-critic: the action for a state equals the mirrored action for the mirrored state with the gait clock
shifted half a cycle. A left/right asymmetry (a limp) is then impossible by construction, not merely discouraged."""
from __future__ import annotations
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from ..control import gait as G

LEG = G.LEG
JSIGN = np.array([1, -1, -1, 1, 1, -1], np.float32)      # hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll
# mirror of a 12-vector of leg quantities: swap legs and flip the sign of roll/yaw joints
LEG_PERM = np.r_[np.arange(6, 12), np.arange(0, 6)]
LEG_SIGN = np.r_[JSIGN, JSIGN]

def _mirror_index():
    """Return (perm, sign) such that mirrored_obs = obs[..., perm] * sign for the 50-dim gait observation."""
    perm = np.arange(G.N_OBS); sign = np.ones(G.N_OBS, np.float32)
    # body-frame linear velocity (x, y, z): y flips; angular velocity (roll, pitch, yaw): roll and yaw flip
    sign[1] = -1; sign[3] = -1; sign[5] = -1
    sign[7] = -1                                           # gravity y
    sign[10] = -1; sign[11] = -1                           # command vy and wz
    for off in (12, 24, 36):                               # joint pos, joint vel, last action
        perm[off:off + LEG] = off + LEG_PERM; sign[off:off + LEG] = LEG_SIGN
    sign[48] = -1; sign[49] = -1                           # clock shifted by half a cycle
    return perm, sign

OBS_PERM, OBS_SIGN = _mirror_index()

def mirror_obs_np(o): return o[..., OBS_PERM] * OBS_SIGN
def mirror_act_np(a): return a[..., LEG_PERM] * LEG_SIGN


class SymPolicy(ActorCriticPolicy):
    def _consts(self, ref):
        if not hasattr(self, "_op") or self._op.device != ref.device:
            self._op = torch.as_tensor(OBS_PERM, device=ref.device); self._os = torch.as_tensor(OBS_SIGN, device=ref.device)
            self._ap = torch.as_tensor(LEG_PERM, device=ref.device); self._as = torch.as_tensor(LEG_SIGN, device=ref.device)

    def _sym(self, obs):
        feats = self.extract_features(obs); self._consts(feats)
        fm = feats[..., self._op] * self._os
        lp, lv = self.mlp_extractor(feats); lpm, lvm = self.mlp_extractor(fm)
        mean = 0.5 * (self.action_net(lp) + self.action_net(lpm)[..., self._ap] * self._as)
        value = 0.5 * (self.value_net(lv) + self.value_net(lvm))
        log_std = 0.5 * (self.log_std + self.log_std[self._ap])
        return self.action_dist.proba_distribution(mean, log_std), value

    def forward(self, obs, deterministic=False):
        dist, value = self._sym(obs); a = dist.get_actions(deterministic=deterministic)
        return a.reshape((-1, *self.action_space.shape)), value, dist.log_prob(a)

    def evaluate_actions(self, obs, actions):
        dist, value = self._sym(obs); return value, dist.log_prob(actions), dist.entropy()

    def get_distribution(self, obs): return self._sym(obs)[0]
    def predict_values(self, obs): return self._sym(obs)[1]
