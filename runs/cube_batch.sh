#!/bin/zsh
cd ~/OmniHumanoid
tag=$1; flag=$2; shift 2; mkdir -p results/$tag; rm -f runs/cube_$tag.done; i=0
for sd in "$@"; do for pr in red1,red2 red1,green red2,green; do
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy runs/walker_human4_6M.zip --pair $pr --seed $sd --quiet --vla runs/vla.pt --vla_drop runs/vla_drop_ft.pt ${=flag} --out results/$tag/c > /dev/null 2>&1 &
  i=$((i+1)); if [ $((i % 6)) -eq 0 ]; then wait; fi
done; done
wait; echo done > runs/cube_$tag.done
