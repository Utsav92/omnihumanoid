#!/bin/zsh
# usage: trip.sh <tag> <pair> <state_in|none> <drop_shift> <use_vla 0/1> <seeds...>
cd ~/OmniHumanoid
tag=$1; pr=$2; st=$3; sh=$4; uv=$5; shift 5; rm -f runs/trip_$tag.done
SL='{"green":0,"red1":1,"red2":2,"bottle":3,"plate":4}'
for sd in "$@"; do
  extra=(); [ "$st" != none ] && extra+=(--state $st); [ "$uv" = 1 ] && extra+=(--vla runs/vla.pt)
  [ "$tag" = t1 ] && extra+=(--vla_drop runs/vla_drop_ft.pt)
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy runs/walker_human4_6M.zip --pair $pr --seed $sd --quiet --jitter_table --table_seed 0 --slots_json $SL --drop_shift=$sh --plate_locator=-0.12,0.09 --drop_deeper=0.07 ${=EXTRA} --save_state results/chain/s_${tag}_$sd.json --record results/chain/${tag}_$sd.npz --out results/chain/${tag} ${extra[@]} > /dev/null 2>&1 &
done
wait; echo done > runs/trip_$tag.done
