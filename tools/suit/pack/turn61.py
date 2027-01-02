# the turn from the clean drawings, in even steps: 41 drawings for each person. new_<p>.npz (premultiplied, canvas)
import clean_at,paths; paths.at=clean_at.at
import turn60,even60,sys,time,os
turn60.at=clean_at.at
import numpy as np
from squash import squash
if __name__=='__main__':
    for p in map(int,sys.argv[1:]):
        t0=time.time(); D,ang=turn60.drawings(p); O=D.copy()
        for a,b in ((10,13),(17,20),(20,23)):
            for j in range(a+1,b): D[j],w=even60.onto(even60.mid4(O[a],O[b],(j-a)/(b-a))[0],O[j]); print(p,j,w,flush=True)
        D[40]=squash(D[40]); D[39]=squash(D[39]); np.savez_compressed('/dev/shm/t/new_%d.npz'%p,D=D.round().clip(0,255).astype(np.uint8)); print(p,'%d s'%(time.time()-t0),[round(a) for a in ang],flush=True)
    os._exit(0)
