#!/bin/zsh
# keep rendering until all frames exist; restart from the first missing frame if the editor dies
cd ~/OmniHumanoidUE; UE=~/EUreal/UE_5.8/Engine/Binaries/Mac; OUT=$HOME/OmniHumanoidUE/Saved/Renders/hq
for k in $(seq 1 40); do
  first=$(python3 -c "
import os
i=0
while i<1498 and os.path.exists('$OUT/f%05d.png'%i): i+=1
print(i)")
  [ "$first" -ge 1498 ] && break
  if ! pgrep -f "MacOS/UnrealEditor /Users.*-game" > /dev/null; then
    R_START=$first R_END=1498 R_W=1920 R_H=1080 R_SPP=16 R_OUT=$OUT R_CFG=LoopCfg $UE/UnrealEditor-Cmd $HOME/OmniHumanoidUE/OmniHumanoidUE.uproject -run=pythonscript -script=$HOME/OmniHumanoidUE/Scripts/s4_cfg.py -unattended -nullrhi -abslog=/tmp/ue_c.log > /dev/null 2>&1
    echo "restart from $first" >> /tmp/ue_loop.log
    $UE/UnrealEditor $HOME/OmniHumanoidUE/OmniHumanoidUE.uproject /Game/Kitchen -game -LevelSequence=/Game/KitchenSeq -MoviePipelineConfig=/Game/LoopCfg -windowed -ResX=1920 -ResY=1080 -notexturestreaming -NoLoadingScreen -abslog=/tmp/ue_loop_run.log > /dev/null 2>&1 &
  fi
  sleep 60
done
echo finished >> /tmp/ue_loop.log
