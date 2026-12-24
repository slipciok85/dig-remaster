import sys; sys.path.insert(0,'/home/claude/work/beasts')
from cos import *
import cv2
K=int(sys.argv[3]) if len(sys.argv)>3 else 6
def epx(L):
    P=np.pad(L,1,mode='edge'); A=P[:-2,1:-1]; B=P[1:-1,2:]; C=P[1:-1,:-2]; Dn=P[2:,1:-1]; o=np.repeat(np.repeat(L,2,0),2,1)
    o[0::2,0::2]=np.where((C==A)&(C!=Dn)&(A!=B),A,L); o[0::2,1::2]=np.where((A==B)&(A!=C)&(B!=Dn),B,L)
    o[1::2,0::2]=np.where((Dn==C)&(Dn!=B)&(C!=A),C,L); o[1::2,1::2]=np.where((B==Dn)&(B!=A)&(Dn!=C),Dn,L); return o
def cel(on,rgb,sig=.42,K=K,ink=True):
    P=3; on=np.pad(on,P); rgb=np.pad(rgb,((P,P),(P,P),(0,0))); h,w=on.shape
    cols,lab=np.unique(rgb.reshape(-1,3),axis=0,return_inverse=True); lab=np.where(on,lab.reshape(h,w),-1).astype(np.int32)
    big=epx(epx(lab)); W,H=w*K*2,h*K*2; F=K*2
    def up(m): return cv2.GaussianBlur(cv2.resize(m.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR),(0,0),sig*F)
    q=(lab>=0); Q=np.pad(q,1); full=np.zeros_like(q)
    for dy in(0,1):
        for dx in(0,1):
            f4=Q[dy:dy+h+0,dx:dx+w]&Q[dy+1:dy+1+h,dx:dx+w]&Q[dy:dy+h,dx+1:dx+1+w]&Q[dy+1:dy+1+h,dx+1:dx+1+w]; full|=f4
    thin=q&~full; tb=np.repeat(np.repeat(thin,4,0),4,1)&(big>=0)
    a=up(big>=0)+.30*cv2.GaussianBlur(cv2.resize(tb.astype(np.float32),(W,H)),(0,0),.5*F); best=np.full(a.shape,-1,np.float32); out=np.zeros(a.shape+(3,),np.float32); soft=np.zeros_like(out)
    for i,c in enumerate(cols.astype(np.float32)):
        m=big==i
        if not m.any(): continue
        u=up(m); t=u>best; best[t]=u[t]; out[t]=c; soft+=u[...,None]*c
    al=(a>.46).astype(np.float32); cover=np.maximum(a,.02)[...,None]
    # the flat tones of the cel, and a little of the round form between them
    wide=cv2.GaussianBlur(soft,(0,0),.75*F)/np.maximum(cv2.GaussianBlur(a,(0,0),.75*F),.02)[...,None]
    o=out*.72+wide*.28
    if ink:
        d=cv2.distanceTransform((al>0).astype(np.uint8),cv2.DIST_L2,5)/F
        k=np.clip(1-(d-.20)/.16,0,1)[...,None]; o=o*(1-k*.62)
    al=cv2.resize(al,(w*K,h*K),interpolation=cv2.INTER_AREA); o=cv2.resize(o,(w*K,h*K),interpolation=cv2.INTER_AREA)
    return o,al,al
if __name__=='__main__':
    T=[]
    for a in sys.argv[1].split(','):
        c,p=(a.split(':')+['0'])[:2]; c=int(c); pals=palettes(rooms[c]); pal=pals[min(int(p),len(pals)-1)]; f=[q for q in frames(c) if q[0].sum()>12]
        if not f: print('none',c); continue
        f.sort(key=lambda q:-q[0].sum()); row=[]
        for on,idx in f[::max(1,len(f)//3)][:3]:
            on=on[:90,:110]; idx=idx[:90,:110]; rgb=pal[idx].copy(); h,w=on.shape; o,al,_=cel(on,rgb); bg=np.array([70,80,110],np.float32)
            x=o*al[...,None]+bg*(1-al[...,None]); y=np.pad(cv2.resize(np.where(on[...,None],rgb,bg).astype(np.float32),(w*K,h*K),interpolation=cv2.INTER_NEAREST),((3*K,3*K),(3*K,3*K),(0,0)),mode='edge'); t=np.hstack([y,x]).astype(np.uint8); k=min(1,620/t.shape[1],300/t.shape[0]); t=cv2.resize(t,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); C=np.zeros((304,624,3),np.uint8); C[:t.shape[0],:t.shape[1]]=t; row.append(C)
        row+=[np.zeros((304,624,3),np.uint8)]*(3-len(row)); cv2.putText(row[0],f'{c} r{rooms[c]} n{len(f)}',(4,298),0,.6,(255,255,0),2); T.append(np.hstack(row))
    cv2.imwrite('/tmp/sut/z.jpg',np.vstack(T)[...,::-1])
