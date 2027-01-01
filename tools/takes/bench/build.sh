#!/bin/bash
S=/home/claude/src/scummvm/backends/graphics/opengl; E=/home/claude/work/drawn/engine; cp $S/remaster_takes.h $S/remaster_walker.h $E/stub/backends/graphics/opengl/
g++ -std=c++11 -O2 -g -Wall -I$E/stub -I$E/stub/backends/graphics/opengl -I/home/claude/src/dep-lin/include $E/sim.cpp $S/remaster_takes.cpp $S/remaster_walker.cpp -o $E/sim /home/claude/src/dep-lin/lib/libdav1d.a -lpthread -ldl
