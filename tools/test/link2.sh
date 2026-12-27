#!/bin/bash
# as link.sh, with a log of the movement that is looked up
cd /home/claude/work/b-linux/scummvm
L=$(make -n -W base/libbase.a VERBOSE_BUILD=1 scummvm 2>/dev/null | grep -- '-o scummvm$' | tail -1 | sed -e "s# engines/access/detection.o# /home/claude/work/harness/nn_test.o /home/claude/run/motion_log.o /home/claude/run/input_test.o /home/claude/run/menu_test.o /home/claude/run/string_test.o /home/claude/run/clock_test.o /home/claude/run/swap_test.o backends/graphics/opengl/remaster_light.o backends/graphics/opengl/remaster_suits.o backends/graphics/opengl/remaster_hud.o $(ls /home/claude/run/renderer_cost.o 2>/dev/null) engines/access/detection.o#" -e "s# -o scummvm\$# -Wl,--allow-multiple-definition -o /home/claude/run/dig-log#")
eval "$L"; ls -la /home/claude/run/dig-log
