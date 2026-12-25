# recordings -> 750..753 for memory.dat: the menu. moved to a line, chosen, back, a setting turned by one notch
import sys; sys.argv=['x']
src=open('/home/claude/work/plus/sfx4/make.py').read().split("wr(650")[0]; exec(src)
def hp(x,f): return sosfilt(butter(2,f,'high',fs=SR,output='sos'),x)
wr(750,trim(hp(rd('move0'),120),-36)[:int(.3*SR)],.42,.002,.16)
wr(751,trim(hp(rd('ok1'),45),-40),.55,.002,.4)
wr(752,trim(hp(rd('back0'),45),-40),.5,.002,.25)
wr(753,trim(hp(rd('turn1'),120),-36)[:int(.34*SR)],.45,.002,.18)
