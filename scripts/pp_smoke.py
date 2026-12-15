import numpy as np, sys
from omni.sim.robot import G1Sim
from omni.sim.envs import kitchen
from omni.control.balance import StandingBalancer
from omni.safety.validator import SafetyMonitor
from omni.skills.manipulation import RightArm
s=G1Sim(kitchen); s.balancer=StandingBalancer(s); s.reset()
sm=SafetyMonitor(s); arm=RightArm(s,sm)
print(arm.ready())
b=s.body_pos('bottle'); r=arm.pick('bottle',b); print(r)
if r.ok:
    pl=s.body_pos('plate'); print(arm.place('bottle',pl[:2],pl[2]+0.005))
    print('bottle',s.body_pos('bottle'),'plate',pl,'viol',sm.violations)
