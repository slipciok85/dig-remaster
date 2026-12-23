# recordings -> 7xx.wav for memory.dat: quiet layers under the effects of 1995, insects, rain on clothes
import sys; sys.argv=['x']
src=open('/home/claude/work/plus/sfx4/make.py').read().split("wr(650")[0]; exec(src)
def hp(x,f): return sosfilt(butter(2,f,'high',fs=SR,output='sos'),x)
for i in range(4): wr(700+i,trim(rd('clank%d'%i),-34),.7,0,.3)
for k,i in ((704,0),(705,2)):
    x=rd('grind%d'%i)[int(.8*SR):int(7.4*SR)]; lp(k,loop(even(hp(x,45),1.),1.6),.16)
for i in range(4): wr(706+i,trim(rd('power%d'%i),-36),.6,.05,.5)
for k,i in ((710,1),(711,2)): wr(k,trim(rd('rubble%d'%i),-36),.6,0,.4)
x=rd('rain1')[int(.3*SR):int(7.7*SR)]; lp(712,loop(even(hp(x,120),.8),1.8),.06)
for i in range(4): wr(714+i,trim(hp(rd('insect%d'%i),400),-32),.5,.05,.25)
