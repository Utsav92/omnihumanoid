#!/bin/zsh
# render all frames, restarting from the first missing one if Blender crashes (Metal shader-cache crash)
cd ~/OmniHumanoid
N=$1; shift
for attempt in $(seq 1 60); do
  first=$(.venv/bin/python -c "
import os
n=$N
i=0
while i<n and os.path.exists('results/blender/frames/f%05d.png'%i): i+=1
print(i)")
  [ "$first" -ge "$N" ] && break
  echo "attempt $attempt from frame $first" >> results/blender/loop.log
  /Applications/Blender.app/Contents/MacOS/Blender -b --python scripts/blender_render2.py -- results/blender/anim2.npz results/blender/frames $first $N 1280 720 28 results/blender/schedule.json >> results/blender/render.log 2>&1
done
echo finished >> results/blender/loop.log
