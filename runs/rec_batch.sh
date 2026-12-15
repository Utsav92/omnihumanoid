#!/bin/zsh
cd ~/OmniHumanoid
rm -f runs/rec_batch.done; i=0
for pr in bottle,red1 bottle,red2 bottle,green bottle,plate red1,red2 red1,green red2,green red1,plate red2,plate green,plate; do
  n=${pr/,/+}
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy runs/walker_human4_6M.zip --pair $pr --seed 90 --quiet --vla runs/vla.pt --vla_drop runs/vla_drop_ft.pt --record results/rec/$n.npz --out results/rec/c > /dev/null 2>&1 &
  i=$((i+1)); if [ $((i % 10)) -eq 0 ]; then wait; fi
done
wait; echo done > runs/rec_batch.done
