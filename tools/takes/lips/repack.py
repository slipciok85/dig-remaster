"""python3 repack.py IN OUT : takes.dat with the clear heads of bake.pkl in it. Only the dozens of drawings in which something has changed are packed anew"""
import sys; sys.path[:0]=['/home/claude/work/lips','/home/claude/dig-page/tools/takes']
import re,struct,subprocess,pickle,os,multiprocessing as mp,numpy as np,cv2
from scipy import ndimage as nd
from takes import *
src=open('/home/claude/dig-page/tools/takes/pack.py').read(); exec(src[src.index('def frame(q):'):src.index('def takes(name):')])
def yuv(c): c=c.astype(np.float32); R,G,B=c[...,0],c[...,1],c[...,2]; Y=.2126*R+.7152*G+.0722*B; return [np.clip(np.round(v),0,255).astype(np.uint8) for v in (Y,(B-Y)/1.8556+128,(R-Y)/1.5748+128)]
def pack_(P,crf=24):
    h,w=P.shape[1:3]; raw=b''.join(frame(p).tobytes() for p in P); c=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','yuv444p','-s','%dx%d'%(w,2*h),'-r','30','-i','-','-c:v','libaom-av1','-crf',str(crf),'-b:v','0','-usage','realtime','-cpu-used','6','-g','12','-keyint_min','12','-lag-in-frames','0','-row-mt','1','-threads','1','-f','ivf','-']; p=subprocess.run(c,input=raw,capture_output=True)
    if p.returncode:
        assert crf>18,p.stderr.decode()[-300:]; return pack_(P,crf-1)
    b=p.stdout; o=32; R=[]
    while o<len(b): n=struct.unpack_from('<I',b,o)[0]; R.append(b[o+12:o+12+n]); o+=12+n
    assert len(R)==len(P),(len(R),len(P)); return R
def tips(D,was,X,Y,w,h):
    "long hair that flew out of the cut-out, and hangs on nothing now"
    m=((was[...,:3].max(2)<62)&(was[...,3]>150)).astype(np.uint8); m[Y:Y+h,X:X+w]=0; n,l=cv2.connectedComponents(m); gone=np.zeros(m.shape,np.uint8)
    for k in range(1,n):
        q=l==k
        if q.sum()<12: continue
        r=[]
        if X>0: y=np.where(q[Y:Y+h,X-1])[0]; r+=list(D[Y+y,X,3])
        if X+w<m.shape[1]: y=np.where(q[Y:Y+h,X+w])[0]; r+=list(D[Y+y,X+w-1,3])
        if Y>0: x=np.where(q[Y-1,X:X+w])[0]; r+=list(D[Y,X+x,3])
        if r and np.mean(np.array(r)<60)>.5: gone|=q.astype(np.uint8)
    if gone.any(): g=cv2.dilate(gone,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))>0; g[Y:Y+h,X:X+w]=False; D[g,3]=0; D[g,:3]=90
    return int(gone.sum())
def work(a):
    i,R=a; T=Takes(SRC); t=T.T[i]; n=t['n']; out={}
    only=R; R=pickle.load(open('/dev/shm/m/R/%d.pkl'%i,'rb'))
    for s in sorted({j//12 for j in only}):
        a0,b0=s*12,min(n,s*12+12); c,al=T.draw(t,a0,b0); D=np.concatenate([c,al[...,None]],3); was=D.copy()
        for j in range(a0,b0):
            if j not in R: continue
            d=R[j]; px=d['px'].astype(np.float32); al_=px[...,3:]; col=np.where(al_>0,px[...,:3]*255/np.maximum(al_,1),90).clip(0,255); X,Y=d['x']-t['x0'],d['y']-t['y0']; h,w=px.shape[:2]; D[j-a0,Y:Y+h,X:X+w]=np.dstack([col,al_]).round().astype(np.uint8)
            if t['person']==2 and 'film' in d: tips(D[j-a0],was[j-a0],X,Y,w,h)
        out[s]=pack_(D)
    return i,out
IN=sys.argv[1] if len(sys.argv)>1 else ''; SRC=sys.argv[3] if len(sys.argv)>3 else IN # SRC: the films before any change, if IN has heads already. A fourth one: {film: drawings}, only their dozens are packed anew
if __name__=='__main__':
    OUT=sys.argv[2]; T=Takes(IN); H=pickle.load(open('/dev/shm/m/R/flags.pkl','rb')); W=list(pickle.load(open(sys.argv[4],'rb')).items()) if len(sys.argv)>4 else [(i,h[0]) for i,h in H.items() if h[0]]; W.sort(key=lambda q:-len(q[1]))
    with mp.Pool(2) as Q: N=dict(Q.imap_unordered(work,W))
    f=open(IN,'rb'); first=min(int(t['off'][0]) for t in T.T); head=bytearray(f.read(first)); g=open(OUT,'wb'); g.write(head); at=first; order=sorted(T.T,key=lambda t:int(t['off'][0])); tab={}
    for t in order:
        o=t['off']; n=t['n']; new=[]; blocks=N.get(t['id'],{})
        for s in range((n+11)//12):
            a0,b0=s*12,min(n,s*12+12)
            if s in blocks:
                for b in blocks[s]: new.append(at); g.write(b); at+=len(b)
            else:
                f.seek(int(o[a0])); g.write(f.read(int(o[b0]-o[a0]))); new+=[at+int(o[j]-o[a0]) for j in range(a0,b0)]; at+=int(o[b0]-o[a0])
        new.append(at); tab[t['id']]=new
    # the table of the places, where it stood
    f.seek(T.head_end)
    for t in T.T:
        p,k,v,fc,n=struct.unpack('<4BH',f.read(6)); f.seek(14-0 if False else 2+2+2+2+4,1); f.seek(n*62,1); f.seek(n*28 if fc else 0,1); here=f.tell(); old=np.frombuffer(f.read((n+1)*4),'<u4'); assert n==t['n'] and (old==t['off']).all(),t['id']; head[here:here+(n+1)*4]=np.array(tab[t['id']],'<u4').tobytes()
    g.seek(0); g.write(head); g.close(); print('films packed anew',len(N),'dozens',sum(len(v) for v in N.values()),'size',at,'before',os.path.getsize(IN))
    U=Takes(OUT); assert all((a['J']==b['J']).all() and a['n']==b['n'] for a,b in zip(T.T,U.T)); c,a=U.draw(U.T[W[0][0]],0,12); print('reads',c.shape)
