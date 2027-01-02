"""reads takes.dat: heads, patches, takes; drawings by ffmpeg"""
import struct,subprocess,numpy as np
KIND={0:'idle',1:'talk',2:'walk',3:'run',4:'start',5:'goL',6:'goR',7:'stopL',8:'stopR',9:'fb',10:'bf',11:'fbin',12:'fbout',13:'bfin',14:'bfout',15:'talk2',16:'portrait',17:'act',18:'things',19:'stump',20:'veW',21:'veR'}
SIGHT=['front','slant','side','back','behind']; PEOPLE=['low','brink','maggie','lowsuit','brinksuit','maggiesuit']
class Takes:
    def __init__(s,path='/dev/shm/m/takes.dat',states=6):
        s.states=states; s.f=open(path,'rb'); f=s.f; R=lambda fmt:struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))
        assert f.read(4)==b'DRTK'; s.version,s.count=R('2I'); s.kx,s.ky=R('2f'); s.cost=[];s.beside=[];s.patch={}
        for p in range(6):
            s.cost.append(R('4i')); s.beside.append([R('2f') for _ in range(5)])
            for v in range(3):
                for k in range(states):
                    x,y,w,h=R('2h2H'); assert w<400 and h<400,'not this many states'; d=f.read(w*h*5)
                    if w: s.patch[p,v,k]=(x,y,np.frombuffer(d,np.uint8).reshape(h,w,5))
        s.head_end=f.tell(); s.T=[]
        for i in range(s.count):
            p,k,v,fc,n,w,h,x0,y0,at=R('4B3H2hf'); q=np.frombuffer(f.read(n*62),np.uint8).reshape(n,62); J=q[:,:56].copy().view('<i2').reshape(n,14,2)/16.; deg=q[:,56:58].copy().view('<i2')[:,0]/16.; near=q[:,58:60].copy().view('<u2')[:,0]; when=q[:,60:62].copy().view('<u2')[:,0]/16.
            face=None;good=None
            if fc: b=np.frombuffer(f.read(n*28),np.uint8).reshape(n,28); face=b[:,:24].copy().view('<f4').reshape(n,2,3).astype(np.float64); good=b[:,24:].copy().view('<u4')[:,0]
            o=np.frombuffer(f.read((n+1)*4),'<u4'); s.T.append(dict(id=i,person=p,kind=k,sight=v,n=n,w=w,h=h,x0=x0,y0=y0,at=at,J=J,deg=deg,near=near,when=when,face=face,good=good,off=o))
        s.tables_end=f.tell()
    def find(s,person,kind,sight): return [t for t in s.T if t['person']==person and t['kind']==kind and t['sight']==sight]
    def ivf(s,t,a=0,b=None):
        b=t['n'] if b is None else b; a0=a//12*12; o=t['off']; r=[b'DKIF'+struct.pack('<HH4sHHIIII',0,32,b'AV01',t['w'],t['h']*2,30,1,b-a0,0)]
        for i in range(a0,b): s.f.seek(int(o[i])); d=s.f.read(int(o[i+1]-o[i])); r.append(struct.pack('<IQ',len(d),i-a0)+d)
        return b''.join(r),a-a0
    def draw(s,t,a=0,b=None):
        "drawings a..b: n x h x w x 3, straight colours, and n x h x w, how much is covered"
        b=t['n'] if b is None else b; d,skip=s.ivf(t,a,b); w,h=t['w'],t['h']
        p=subprocess.run(['ffmpeg','-v','error','-f','ivf','-i','-','-f','rawvideo','-pix_fmt','yuv444p','-'],input=d,capture_output=True); assert p.returncode==0,p.stderr.decode()[-400:]
        q=np.frombuffer(p.stdout,np.uint8).reshape(-1,3,2*h,w)[skip:]; Y,U,V=q[:,0,:h].astype(np.float32),q[:,1,:h].astype(np.float32)-128,q[:,2,:h].astype(np.float32)-128; A=q[:,0,h:].astype(np.int32); A=np.where(A<8,0,np.where(A>246,255,A)).astype(np.uint8)
        return np.stack([(Y+1.5748*V),(Y-.1873*U-.4681*V),(Y+1.8556*U)],-1).round().clip(0,255).astype(np.uint8),A
    def heads(s,t,a=0,b=None,lot=36,rx=96,up=112,down=96):
        "the same, but only what lies around the head, and little by little: yields number, colours, cover, x0, y0"
        b=t['n'] if b is None else b; h=t['J'][:,10]*(s.kx,s.ky)
        for k in range(a//12*12,b,lot):
            c,al=s.draw(t,max(a,k),min(b,k+lot))
            for j in range(len(c)):
                i=max(a,k)+j; x=int(h[i,0]-t['x0']); y=int(h[i,1]-t['y0']); x0,x1=max(0,x-rx),min(t['w'],x+rx); y0,y1=max(0,y-up),min(t['h'],y+down)
                if x1-x0<20 or y1-y0<20: x0,x1,y0,y1=0,t['w'],0,t['h']
                yield i,c[j,y0:y1,x0:x1].copy(),al[j,y0:y1,x0:x1].copy(),t['x0']+x0,t['y0']+y0
