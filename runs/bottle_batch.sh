#!/bin/zsh
cd ~/OmniHumanoid
pol=$1; out=$2; shift; shift; mkdir -p $out; rm -f runs/bottle_batch.done; i=0
for sd in "$@"; do for pr in bottle,red1 bottle,red2 bottle,green bottle,plate; do
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy $pol --pair $pr --seed $sd --quiet --vla runs/vla.pt --vla_drop runs/vla_drop_ft.pt --out $out/c > /dev/null 2>&1 &
  i=$((i+1)); if [ $((i % 6)) -eq 0 ]; then wait; fi
done; done
wait; echo done > runs/bottle_batch.done
