#!/bin/bash
# the real game without its new graphics on another hidden display: only what it does, but fast. fast.sh; then DIGCMD commands. FASTN=2 for a second one beside it
cd /home/claude/run; N=$FASTN; D=$((78-${N:-0})); [ "$D" = 78 ] || D=$((77-N)); pkill -f "Xvfb :$D " 2>/dev/null; pkill -9 -x dig-fast$N 2>/dev/null; sleep .5; Xvfb :$D -screen 0 1280x720x24 >/dev/null 2>&1 &
sleep 1.5; cd /home/claude/run; N=$FASTN; D=$((78-${N:-0})); [ "$D" = 78 ] || D=$((77-N)); cp -f ${EXE:-dig-log} dig-fast$N; mkdir -p ${SAVES:-saves2}
DIGCMD=/tmp/digf$N.cmd DISPLAY=:$D SDL_AUDIODRIVER=dummy LIBGL_ALWAYS_SOFTWARE=1 setsid nohup ./dig-fast$N --config=/home/claude/run/dig_fast.ini --gfx-mode=${MODE:-surfacesdl} --extrapath=/home/claude/work/testdata --themepath=/home/claude/work/testdata --savepath=/home/claude/run/${SAVES:-saves2} --logfile=/home/claude/run/log_fast$N.txt --path=/home/claude/game/data --no-fullscreen dig > out_fast$N.txt 2>&1 </dev/null &
