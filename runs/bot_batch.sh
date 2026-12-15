#!/bin/zsh
cd ~/OmniHumanoid
tag=$1; flag=$2; shift 2; mkdir -p results/$tag; rm -f runs/bot_$tag.done
for sd in "$@"; do
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy runs/walker_human4_6M.zip --pair bottle,plate --seed $sd --quiet --jitter_table --table_seed 0 --slots_json '{"green":0,"red1":1,"red2":2,"bottle":3,"plate":4}' --drop_shift=-0.17,0 --plate_locator=-0.12,0.09 --drop_deeper=0.07 --vla runs/vla.pt --vla_drop runs/vla_drop_ft.pt --z2 0.02 ${=flag} --out results/$tag/c > /dev/null 2>&1 &
done
wait; echo done > runs/bot_$tag.done
