import numpy as np,cv2,os,sys
def load(n):
    d=np.fromfile(f'/home/claude/work/dump/{n}.san.raw',np.uint8).reshape(-1,64772)
    out=[]
    for r in d:
        pal=r[4:772].reshape(256,3); out.append(pal[r[772:].reshape(200,320)][...,::-1])
    return np.stack(out)
def cuts(n,F):
    t={}
    for l in open('/home/claude/src/crops.txt'):
        p=l.split()
        if p and p[0]==n:
            for k in p[1:]:
                if '=' in k: t[int(k.split('=')[0])]=1
    c={0}|{k-1 for k in t}
    for i in range(1,len(F)):
        if np.abs(F[i].astype(int)-F[i-1]).mean()>38: c.add(i)
    return sorted(x for x in c if x<len(F))
if __name__=='__main__':
    for n in ('sq9','sq3'):
        F=load(n); c=cuts(n,F); d=[np.abs(F[i].astype(int)-F[i-1]).mean() for i in range(1,len(F))]
        print(n,len(F),'cuts',c,'still',sum(x<.05 for x in d))
        idx=np.linspace(0,len(F)-1,40).astype(int)
        cv2.imwrite(f'/home/claude/work/shots/{n}.png',np.vstack([np.hstack([F[i] for i in idx[k:k+8]]) for k in range(0,40,8)]))
