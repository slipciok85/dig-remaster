#!/bin/bash
# the module of the engine as a library for python, and its data
cd /home/claude/work/lips; G=/home/claude/work/scummvm
cat > /dev/shm/m/w.cpp <<'X'
#include <cstdio>
#include "backends/graphics/opengl/remaster_mouth.h"
static OpenGL::RemasterMouth g;
extern "C" bool mouth_open(const char *p) { FILE *f = fopen(p, "rb"); if (!f) return false; char head[8]; bool ok = fread(head, 1, 8, f) == 8 && g.read([&](void *to, size_t n) { return fread(to, 1, n, f) == n; }); fclose(f); return ok; }
extern "C" void mouth_paint(int p, int s, const float *m, float share, float more, float gone, int state, int x, int y, int w, int h, uint8_t *px) { if (state >= 0) g.paint(p, s, m, share, more, gone, state, x, y, w, h, px); }
extern "C" void mouth_look(int p, int s, int eye, const float *m, float share, float more, int lids, int x, int y, int w, int h, uint8_t *px) { g.look(p, s, eye, m, share, more, lids, x, y, w, h, px); }
X
python3 pack.py /dev/shm/m/mouths.dat "$@" && g++ -std=c++11 -O2 -Wall -shared -fPIC -I$G -o /dev/shm/m/libmouth.so /dev/shm/m/w.cpp $G/backends/graphics/opengl/remaster_mouth.cpp
