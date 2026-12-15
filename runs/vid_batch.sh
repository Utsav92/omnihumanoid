#!/bin/zsh
cd ~/OmniHumanoid
rm -f runs/vid_batch.done; i=0
for pr in bottle,red1 bottle,red2 bottle,green bottle,plate red1,red2 red1,green red2,green red1,plate red2,plate green,plate; do
  n=${pr/,/+}
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy runs/walker_human4_6M.zip --pair $pr --seed 90 --quiet --vla runs/vla.pt --vla_drop runs/vla_drop_ft.pt --video results/allvid/raw_$n.mp4 --out results/allvid/c > /dev/null 2>&1 &
  i=$((i+1)); if [ $((i % 5)) -eq 0 ]; then wait; fi
done
wait; echo done > runs/vid_batch.done
