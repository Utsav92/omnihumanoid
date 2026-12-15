#!/bin/zsh
# real table-2 images for the placing model: expert drop points, table jittered, nothing placed by a model
cd ~/OmniHumanoid
pol=$1; shift; rm -f runs/dump_batch.done; i=0
for sd in "$@"; do for pr in bottle,red1 bottle,red2 bottle,green red1,red2 red1,green red2,green red1,plate red2,plate green,plate bottle,plate; do
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy $pol --pair $pr --seed $sd --quiet --jitter_table --dump_drop runs/real_drop --out results/dump/c > /dev/null 2>&1 &
  i=$((i+1)); if [ $((i % 6)) -eq 0 ]; then wait; fi
done; done
wait; echo done > runs/dump_batch.done
