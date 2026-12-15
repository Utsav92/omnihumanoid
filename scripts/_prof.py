import sys, runpy, inspect, collections
import omni.skills.manipulation as mp
rows = []
def wrap(cls, name):
    f = getattr(cls, name)
    def w(self, *a, **k):
        t0 = self.s.time; r = f(self, *a, **k); caller = inspect.stack()[1]
        rows.append((t0, self.s.time - t0, name, caller.function + ":" + str(caller.lineno), str(a)[:50])); return r
    setattr(cls, name, w)
for n in ("cart", "joint_move", "set_hand", "ready", "pick", "place"): wrap(mp.RightArm, n)
sys.argv = ["carry_pair.py"] + sys.argv[1:]
try: runpy.run_path("scripts/carry_pair.py", run_name="__main__")
finally:
    for t0, dt, n, c, a in rows:
        if dt > 0.25: print(f"PROF t={t0:6.1f} +{dt:5.1f}s {n:10s} {c:14s} {a}")
