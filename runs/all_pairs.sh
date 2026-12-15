#!/bin/zsh
# usage: all_pairs.sh <policy> <outdir> <seeds...> : every pair of {bottle, red1, red2, green, plate}, VLA chooses the objects and where they go
cd ~/OmniHumanoid
pol=$1; out=$2; shift; shift; mkdir -p $out; rm -f runs/all_pairs.done; i=0
for sd in "$@"; do for pr in bottle,red1 bottle,red2 bottle,green bottle,plate red1,red2 red1,green red2,green red1,plate red2,plate green,plate; do
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy $pol --pair $pr --seed $sd --quiet --vla runs/vla.pt --vla_drop runs/vla_drop_ft.pt --out $out/c > $out/log_${pr}_$sd.txt 2>&1 &
  i=$((i+1)); if [ $((i % 5)) -eq 0 ]; then wait; fi
done; done
wait; echo done > runs/all_pairs.done
