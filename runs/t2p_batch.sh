#!/bin/zsh
# two-red-cube trip from the saved step-1 state, perturbed start pose: t2p_batch.sh <tag> "<flags>" seeds...
cd ~/OmniHumanoid
tag=$1; flag=$2; shift 2; mkdir -p results/$tag; rm -f runs/t3b_$tag.done
for sd in "$@"; do
  MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/carry_pair.py --policy runs/walker_human4_6M.zip --pair red1,red2 --seed $sd --quiet --jitter_table --table_seed 0 --slots_json '{"green":0,"red1":1,"red2":2,"bottle":3,"plate":4}' --drop_shift=0.28,0 --plate_locator=-0.12,0.09 --drop_deeper=0.07 --bottle_locator=-0.37,0.185,0.06,0.04 --state results/chain/s_t1_91.json --save_state results/$tag/s_$sd.json --perturb 0.03 --vla runs/vla.pt --tempo 1.3 --vcarry 0.6 --vfree 0.8 --pause 75 --z2 0.02 ${=flag} --out results/$tag/c > /dev/null 2>&1 &
done
wait; echo done > runs/t3b_$tag.done
