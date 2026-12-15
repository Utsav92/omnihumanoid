#!/bin/zsh
cd ~/OmniHumanoid; done_list=""
while true; do
  for f in $(ls runs/gait_sym/sym_*_steps.zip 2>/dev/null | sort -t_ -k2 -n); do
    case "$done_list" in *"$f"*) continue;; esac
    done_list="$done_list $f"
    echo "== $f" >> runs/sym_eval.log
    MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/eval_stops_policy.py $f 3 2>&1 | grep policy-stand >> runs/sym_eval.log
    MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/eval_stops.py $f 3 2>&1 | grep "^runs" >> runs/sym_eval.log
  done
  [ -f runs/gait_sym/final.zip ] && break
  sleep 30
done
echo watcher-finished >> runs/sym_eval.log
