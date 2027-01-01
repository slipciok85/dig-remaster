"""the painted actions of the game, small: match/old.npz (one row for each different picture of a pose)"""
import sys; sys.path[:0]=['/home/claude/work/drawn']
import numpy as np,cv2,collections,pickle
from acts import load,art
import struct
FX,FY=1.10,1.15; CELL=10; N=96
WALK={18,14,16,15,17}
STANDS={42,31,70,53,67,37,48,173,162,209,197,165,164,108,98,132,102,129}
def cells(rgba,sx,sy):
    "premultiplied colours and how much is covered, one cell for CELL pixels of the drawings; rgba premultiplied, uint8"
    h,w=rgba.shape[:2]; W,H=max(1,int(round(w*sx/CELL*4))),max(1,int(round(h*sy/CELL*4))); a=cv2.resize(rgba.astype(np.float32)/255,(W,H),interpolation=cv2.INTER_AREA); c=np.zeros((N*4,N*4,4),np.float32); W,H=min(W,N*4),min(H,N*4); c[:H,:W]=a[:H,:W]; c=cv2.GaussianBlur(c,(0,0),3.2); return cv2.resize(c,(N,N),interpolation=cv2.INTER_AREA)
def kindof(a):
    "whose clothes: 0 Low, 1 Brink, 2 Maggie, 3 a space suit"
    al=a[...,3]>200; c=np.where(al[...,None],a[...,:3],0).astype(int); r,g,b=c[...,0],c[...,1],c[...,2]; n=max(1,al.sum()); mx,mn=c.max(2),c.min(2)
    grey=al&(mx-mn<34)&(mx>85)&(mx<190); orange=al&(r>105)&(b<.42*r)&(g<.62*r); navy=al&(mx<95)&(b>=r+4); white=al&(mn>200); return grey.sum()/n,orange.sum()/n,navy.sum()/n,white.sum()/n
if __name__=='__main__':
    A,P=load(); C=collections.defaultdict(list)
    for i,p in enumerate(P): C[p['costume']].append(i)
    K=sorted(k for k in C if k not in WALK and any(P[i]['kind']==2 for i in C[k])); seen={}; rows=[]; F=[]
    for k in K:
        for i in C[k]:
            p=P[i]
            if p['kind']!=2: continue
            for q in p['parts']:
                (a,x,y,sc,fl,cut)=q; key=a
                if key in seen: continue
                w,h,s,z=A[a]; base=-1; bf=0
                if s&16: base,bf=struct.unpack_from('<II',z,0)
                if s&32: continue
                im=art(A,a)
                if im is None: continue
                e=1.; seen[key]=len(rows); f=cells(im,e*FX,e*FY); rows.append(dict(art=a,e=e,w=w,h=h,behind=base,bflip=bf,who=kindof(im),costume=k)); F.append(f)
    np.savez_compressed('/home/claude/work/drawn/match/old.npz',F=np.stack(F).astype(np.float16)); pickle.dump((rows,seen),open('/home/claude/work/drawn/match/old.pkl','wb')); print(len(rows),len(K))
    many=[i for k in K for i in C[k] if P[i]['kind']==2 and len(P[i]['parts'])!=1]; cut=[i for k in K for i in C[k] if P[i]['kind']==2 and any(q[5] for q in P[i]['parts'])]; print('several parts',len(many),'cut',len(cut),'poses',sum(P[i]['kind']==2 for k in K for i in C[k]))
