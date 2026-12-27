#!/bin/bash
# mk.sh N seed minutes [from to] : starts the version with memory checks as game N and lets the random player loose
cd /home/claude/run; export ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1; N=$1; mkdir -p saves8$N; cp saves4/* saves8$N/
FASTN=$N SAVES=${SV:-saves8$N} EXE=${EXE:-/home/claude/work/b-asan/dig-san} MODE=${MODE:-surfacesdl} bash fast.sh; sleep ${W:-22}
FASTN=$N SLOWER=${SLOWER:-1.5} timeout $(($3*60+400)) python3 monkey.py $2 $3 $4 $5 > /tmp/mk_$N.txt 2>&1
