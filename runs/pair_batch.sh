#!/bin/zsh
# usage: pair_batch.sh <policy> <seeds...>   (runs every pair type for the given seeds, 5 at a time)
cd ~/OmniHumanoid
pol=$1; shift
jobs_list=()
for sd in "$@"; do for pr in ${=PAIRS}; do jobs_list+=("$pr $sd"); done; done
i=0
for j in "${jobs_list[@]}"; do
  set -- ${=j}
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy $pol --pair $1 --seed $2 --quiet > runs/cpb_$1_$2.log 2>&1 &
  i=$((i+1)); if [ $((i % 5)) -eq 0 ]; then wait; fi
done
wait
echo done > runs/pair_batch.done
