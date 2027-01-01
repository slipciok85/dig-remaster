cd /home/claude/work/drawn
python3 pack.py join /home/claude/work/testdata/takes2.dat > /tmp/join.log 2>&1 && mv /home/claude/work/testdata/takes2.dat /home/claude/work/testdata/takes.dat
echo "done $?" >> /tmp/join.log
