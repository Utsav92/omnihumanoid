#!/bin/zsh
cd ~/OmniHumanoid
for batch in "100 101 102 103 104 105 106 107 108 109" "110 111 112 113 114 115 116 117 118 119"; do
  for sd in ${=batch}; do MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python scripts/run_mission.py --policy runs/walker_track.zip --carry_v 0.4 --carry_w 0.6 --carry_time 90 --seed $sd > runs/m_seed$sd.log 2>&1 & done
  wait
done
echo batch-done > runs/mission_batch.done
