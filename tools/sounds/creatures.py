# recordings -> 7xx.wav for memory.dat: what the animals, the spirits and the great sphere sound like
import sys; sys.argv=['x']
src=open('/home/claude/work/plus/sfx4/make.py').read().split("wr(650")[0]; exec(src)
def hp(x,f): return sosfilt(butter(2,f,'high',fs=SR,output='sos'),x)
def cut(x,a,b): return x[int(a*SR):int(b*SR)].copy()
s0,s1,s2=(rd('step%d'%i) for i in range(3))
for k,x in ((720,cut(s0,.2,.92)),(721,cut(s0,.9,1.5)),(722,cut(s1,.33,1.1)),(723,cut(s2,.2,.95)),(724,cut(s2,1.33,2.1))): wr(k,hp(x,35),.7,.004,.35)
b=hp(rd('breath1')[int(.4*SR):],40); lp(726,loop(b,1.2),.07)
for i in range(2): wr(727+i,trim(hp(rd('spider%d'%i),300),-34),.5,.01,.3)
for i in range(2): wr(730+i,trim(hp(rd('wing%d'%i),60),-34),.55,.04,.4)
for i in range(3): wr(733+i,trim(rd('spirit%d'%i),-36),.5,.25,1.)
x=rd('sphere1')[int(.7*SR):]; lp(736,loop(even(x,1.5),2.),.10)
for i in range(3): wr(737+i,trim(hp(rd('small%d'%i),300),-30),.4,.004,.12)
wr(740,trim(hp(rd('turtle0'),80),-32),.5,.05,.5)
