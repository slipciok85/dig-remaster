#!/bin/bash
set -e
B=/home/claude/work/b-linux/scummvm; P=/home/claude/work/dep-linux; H=/home/claude/work/harness; cd $B
F="-std=c++11 -O2 -fno-operator-names -w -DHAVE_CONFIG_H -DRELEASE_BUILD -DSDL_BACKEND -DUSE_SDL2 -DPOSIX -DHAS_POSIX_SPAWN -DHAS_FSEEKO_OFFT_64 -DDATA_PATH=\"/x\" -DPLUGIN_DIRECTORY=\"/x\" -DENABLE_SCUMM=STATIC_PLUGIN -DENABLE_SCUMM_7_8 -I. -I/home/claude/work/scummvm -I/home/claude/work/scummvm/engines -I$P/include/SDL2 -I$P/include"
g++ $F -c $H/people.cpp -o $H/people.o
L=$(make -n -W base/libbase.a VERBOSE_BUILD=1 scummvm 2>/dev/null | grep -- '-o scummvm$' | tail -1 | sed -e "s# backends/platform/sdl/posix/posix-main.o# $H/people.o#" -e "s# -o scummvm\$# base/version.o -o $H/people#")
eval "$L"; ls -la $H/people
