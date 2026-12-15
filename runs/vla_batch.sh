#!/bin/zsh
# usage: vla_batch.sh <extra flags> -- <seeds...>   : closed-loop runs with the VLA choosing the objects, every non-plate pair type
cd ~/OmniHumanoid
extra=(); while [ "$1" != "--" ]; do extra+=("$1"); shift; done; shift
i=0
for sd in "$@"; do for pr in bottle,red1 bottle,green red1,red2 red1,green; do
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy runs/walker_sym10M.zip --pair $pr --seed $sd --quiet --vla runs/vla.pt "${extra[@]}" --out results/vla_carry > runs/vb_${pr}_$sd.log 2>&1 &
  i=$((i+1)); if [ $((i % 5)) -eq 0 ]; then wait; fi
done; done
wait; echo done > runs/vla_batch.done
