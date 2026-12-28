# How the creatures move from each picture to the next one, for ways.dat. No picture data in it. FILM (Apache-2.0) measures it.
# venvf/bin/python ways.py run   (needs side/ways.pkl from waypairs.py) ; python ways.py pack OUT
import sys,os,struct,zlib,pickle,time,numpy as np,cv2
sys.path.insert(0,'/home/claude/work/py')
P64=np.uint64(0x100000001B3); _pow=None
def key64(q):
    'number of a picture, the same as RemasterWays::key()'
    global _pow
    px,on,x,y=q; h,w=on.shape; v=np.concatenate([np.array([w,h,x+1000,y+1000],np.int64),np.where(on,px.astype(np.int64)+1,0).ravel()]).astype(np.uint64)+np.uint64(1)
    if _pow is None or len(_pow)<len(v):
        n=max(len(v),60000); _pow=np.ones(n,np.uint64)
        with np.errstate(over='ignore'):
            for i in range(1,n): _pow[i]=_pow[i-1]*P64
    with np.errstate(over='ignore'): return int((v*_pow[:len(v)][::-1]).sum(dtype=np.uint64))
OUT='/home/claude/work/side/ways/'
def box(qa,qb,m=4):
    x0=min(qa[2],qb[2])-m; y0=min(qa[3],qb[3])-m; x1=max(qa[2]+qa[1].shape[1],qb[2]+qb[1].shape[1])+m; y1=max(qa[3]+qa[1].shape[0],qb[3]+qb[1].shape[0])+m; return x0,y0,x1+((x1-x0)&1),y1+((y1-y0)&1)
if __name__=='__main__' and sys.argv[1]=='run':
    import waytest as W
    from shown import R
    os.makedirs(OUT,exist_ok=True); O,pic,room=pickle.load(open('/home/claude/work/side/ways.pkl','rb')); n=0; t0=time.time(); J=[(i,a,b) for i,L in O.items() for a,b in L]; print(len(J),flush=True)
    for i,a,b in J:
        f=f'{OUT}{i}_{a[:12]}_{b[:12]}.npz'; n+=1
        if os.path.exists(f): continue
        qa,qb=pic[i,a],pic[i,b]; x0,y0,x1,y1=bx=box(qa,qb); pal=R[room[i]].pal; bg=(92,90,98); W.Z=3 if (x1-x0)*(y1-y0)<9000 else 2
        fa,ma=W.frame(qa,bx,pal,bg); fb,mb=W.frame(qb,bx,pal,bg); A,B=W.big(fa),W.big(fb); Aa,Ba=W.big(ma),W.big(mb); mid,fw,bw=W.flows(A,B); g=W.grid(fw,bw,y1-y0,x1-x0); q=np.clip((g*4).round(),-127,127).astype(np.int8)
        c,al=W.tween(A,Aa,B,Ba,(q/4.).astype(np.float32),.5); m=c*al[...,None]+np.array(bg)*(1-al[...,None]); e=np.abs(cv2.GaussianBlur(m.astype(np.float32),(0,0),W.Z*.8)-cv2.GaussianBlur(mid.astype(np.float32),(0,0),W.Z*.8)).max(-1); e=cv2.resize(e,(q.shape[1],q.shape[0]),interpolation=cv2.INTER_AREA)
        on=cv2.resize(np.maximum(Aa,Ba),(q.shape[1],q.shape[0]),interpolation=cv2.INTER_AREA)>20; np.savez_compressed(f,q=q,e=np.clip(e,0,255).astype(np.uint8),on=on,ox=x0,oy=y0,a=np.uint64(key64(qa)),b=np.uint64(key64(qb)))
        if n%50==0: print(n,i,round(time.time()-t0),'s, error',round(float(e[on].mean()),1),flush=True)
    print('WAYS DONE',flush=True)
if __name__=='__main__' and sys.argv[1]=='pack':
    import glob; E={}; bad=0
    for f in sorted(glob.glob(OUT+'*.npz')):
        z=np.load(f); q,e,on=z['q'],z['e'],z['on']
        if on.sum()==0: continue
        d=(e>46)&on; share=d.sum()/on.sum()
        if share>.30: bad+=1; continue
        d=cv2.dilate(d.astype(np.uint8),np.ones((3,3),np.uint8)); gh,gw=on.shape; p=np.stack([q[...,0],q[...,1],d.astype(np.int8)]); x=np.diff(p,axis=2,prepend=0); x[:,1:,0]=p[:,1:,0]-p[:,:-1,0]
        if gw>255 or gh>255: bad+=1; continue
        E[int(z['a']),int(z['b'])]=struct.pack('<hhBB',int(z['ox']),int(z['oy']),gw,gh)+zlib.compress(x.astype(np.int8).tobytes(),9)
    K=sorted(E); head=b'DRV1'+struct.pack('<i',len(K)); at=len(head)+24*len(K); idx=b''
    for k in K: idx+=struct.pack('<QQII',k[0],k[1],at,len(E[k])); at+=len(E[k])
    open(sys.argv[2],'wb').write(head+idx+b''.join(E[k] for k in K)); print(len(K),'ways',bad,'left out',at//1024,'KB')
