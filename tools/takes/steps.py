"how long the steps of a take are and how many frames they last"
from gait import *
def way(t,sight):
    "the feet along the way he goes (forward +) in paint px, how high they are"
    # forward on the picture: side -x; slant -x and down; front down; back (faces right) +x and up; behind up
    ax={'side':(-1,0),'slant':(-.9,.43),'front':(0,1),'back':(.9,-.43),'behind':(0,-1)}[sight]
    f=(t[:,[29,30],:2]+t[:,[31,32],:2])/2; return f@np.float32(ax)
def main(film,p,s):
    P,t,r,sx,sy=load(film,p,s); w=way(t,s); d=w[:,0]-w[:,1]; d=gf(d,1.)
    # the feet are farthest apart at every step
    e=[i for i in range(3,len(d)-3) if abs(d[i])==max(abs(d[i-3:i+4])) and abs(d[i])>.35*np.abs(d).max()]
    print('%-14s %-7s %-7s'%(film,p,s),'steps at',[(i,'L' if d[i]>0 else 'R',int(abs(d[i]))) for i in e])
if __name__=='__main__':
    for a in (('low_side_a','low','side'),('low_walk4','low','front'),('low_walk4','low','slant'),('low_walk4','low','back'),('low_walk4','low','behind'),('side_walk_bm','brink','side'),('brink_walk4','brink','front'),('brink_walk4','brink','slant'),('brink_walk4','brink','back'),('brink_walk4','brink','behind'),('side_walk_bm','maggie','side'),('mag_walk4','maggie','front'),('mag_walk4','maggie','slant'),('mag_walk4','maggie','back'),('mag_walk4','maggie','behind'),('side_run3','low','side'),('side_run3','brink','side'),('side_run3','maggie','side')): main(*a)
