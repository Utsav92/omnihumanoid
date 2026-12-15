#!/bin/zsh
cd ~/OmniHumanoid
for batch in "700 701 702 703 704" "705 706 707 708 709" "710 711 712 713 714" "715 716 717 718 719"; do
  for sd in ${=batch}; do MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/run_mission.py --policy runs/walker_sym10M.zip --slide_out 0 --stand balancer --carry_time 60 --seed $sd > runs/m_seed$sd.log 2>&1 & done
  wait
done
echo done > runs/mission_batch2.done
