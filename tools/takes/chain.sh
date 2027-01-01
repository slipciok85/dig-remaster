cd /home/claude/work/drawn; date +%T > /tmp/pipe7.log
SOFT=1 python3 gentler.py write 1.5 .25 > /tmp/gentler.log 2>&1; SOFT=1 python3 seq.py pace /home/claude/src/scummvm/engines/scumm/remaster_pace.inc >> /tmp/gentler.log 2>&1; echo "gentler $(date +%T)" >> /tmp/pipe7.log
bash /tmp/poses.sh
tail -1 /tmp/scenes.log | grep -q "^poses 0" || { echo "poses failed" >> /tmp/pipe7.log; exit; }
python3 fillpose.py /tmp/suits.new /tmp/suits.new2 match/rm_all >> /tmp/pipe7.log 2>&1 || { echo "fillpose failed" >> /tmp/pipe7.log; exit; }
cp /tmp/suits.new2 /home/claude/work/testdata/suits.dat.new; mv -f /home/claude/work/testdata/suits.dat.new /home/claude/work/testdata/suits.dat; echo "poses $(date +%T)" >> /tmp/pipe7.log
rm -f /tmp/act.*.busy
L=$(python3 /tmp/lack.py 2>> /tmp/pipe7.log); echo "lacks: $L" >> /tmp/pipe7.log
for c in $L; do OMP_NUM_THREADS=2 python3 acttakes.py $c; done > /tmp/enc.b.log 2>&1
OMP_NUM_THREADS=2 python3 clean.py clips > /tmp/clean4.log 2>&1
python3 mend.py > /tmp/mend2.log 2>&1
echo "clean $(date +%T)" >> /tmp/pipe7.log
python3 bridges.py make > /tmp/bri3.log 2>&1
python3 bridges.py encode >> /tmp/bri3.log 2>&1
echo "bridges $(date +%T)" >> /tmp/pipe7.log
python3 /tmp/restump.py > /tmp/restump.log 2>&1
bash /tmp/join.sh; tail -1 /tmp/join.log >> /tmp/pipe7.log
echo "joined $(date +%T)" >> /tmp/pipe7.log
