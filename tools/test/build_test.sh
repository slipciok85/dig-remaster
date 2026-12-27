#!/bin/bash
# builds dig-log: the real game with the network server, a log of the movement and commands from /tmp/dig.cmd. With "cost" it also says how long everything takes.
python3 /home/claude/run/gen.py; cd /home/claude/work/b-linux/scummvm; rm -f /home/claude/run/renderer_cost.o
P=("backends/graphics/opengl/remaster_motion motion_log" "engines/scumm/input input_test" "engines/scumm/remaster_menu menu_test" "engines/scumm/string string_test" "backends/platform/sdl/sdl clock_test" "backends/graphics/openglsdl/openglsdl-graphics swap_test"); [ "$1" = cost ] && P+=("backends/graphics/opengl/remaster_renderer renderer_cost")
for p in "${P[@]}"; do set -- $p
C=$(make -n -W /home/claude/work/scummvm/$1.cpp VERBOSE_BUILD=1 $1.o 2>/dev/null | grep -- "-c " | tail -1)
D=$(echo "$C" | sed -e "s#/home/claude/work/scummvm/$1.cpp#/home/claude/run/$2.cpp#" -e "s#-o $1.o#-o /home/claude/run/$2.o#" -e 's#-MF [^ ]*##'); eval "$D -I/home/claude/work/scummvm/engines" 2>&1 | grep -E "error"; done
bash /home/claude/run/link2.sh 2>&1 | tail -3
