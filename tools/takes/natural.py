"""the natural speed of a film: where in its time each of its drawings lies, counted in 48ths of a second. What stands still in the film takes no time.
python3 natural.py [clip ...]: works it out for all films that are used, match/steps/<clip>.npz"""
import sys,os; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np
D_='/home/claude/work/drawn/'; S_=D_+'match/steps/'; FPS=24.
def steps(clip):
    "-> pos of each number of the film, d: how far the quickest part of him goes to the next one, in pixels of the drawings"
    f=D_+'out/act_%s.npz'%clip; o=S_+clip+'.npz'
    if not os.path.exists(o) or os.path.getmtime(o)<os.path.getmtime(f):
        from acttakes import moved; z=np.load(f); D=z['D']; t=z['t'].astype(float); d=np.array([moved(D[i],D[i+1]) for i in range(len(D)-1)]+[0.])
        real=np.abs(np.diff(t))/FPS*48; pos=np.r_[0.,np.cumsum(np.clip(np.minimum(real,1.+2.*d[:-1]),.3,None))]; np.savez(o,pos=pos,d=d)
    z=np.load(o); return z['pos'],z['d']
def drawings(clip,new,count):
    "where each packed drawing lies. new: number of the film -> packed drawing, -1 for those that are not in it"
    pos,_=steps(clip); new=np.asarray(new); n=np.nonzero(new>=0)[0]; k=new[n]; u,i=np.unique(k,return_index=True); p=np.array([pos[n[k==q]].mean() for q in u]); w=np.interp(np.arange(count),u,p)
    if len(w)>1 and w[-1]<w[0]: w=w[0]-w # it is packed backwards
    w=w-w.min(); return np.maximum.accumulate(w+np.arange(count)*1e-3)
if __name__=='__main__':
    import acttakes; todo=sys.argv[1:] or sorted({c for p in ('low','brink','maggie') for c in acttakes.used(p)})
    for c in todo:
        if os.path.exists(D_+'out/act_%s.npz'%c): pos,d=steps(c); print(c,len(pos),'numbers, %.1f s'%(pos[-1]/48),'steps %.1f-%.1f'%(np.diff(pos).min(),np.diff(pos).max()),flush=True)
