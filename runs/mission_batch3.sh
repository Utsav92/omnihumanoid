#!/bin/zsh
cd ~/OmniHumanoid
for batch in "800 801 802 803 804" "805 806 807 808 809" "810 811 812 813 814" "815 816 817 818 819"; do
  for sd in ${=batch}; do MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/run_mission.py --policy runs/walker_sym10M.zip --slide_out 0 --stand balancer --carry_time 60 --seed $sd > runs/m_seed$sd.log 2>&1 & done
  wait
done
echo done > runs/mission_batch3.done
