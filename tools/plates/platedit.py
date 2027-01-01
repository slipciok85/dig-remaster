"""changes single things in plates.dat: only the blocks of 8 x 8 pixels that are changed are coded anew, all the others stay exactly as they are
p=Plates(file); im=p.image(room); p.put(room, x, y, picture) ; p.things[room]=[...]; p.save(out)"""
import struct,zlib,numpy as np,cv2
AT=np.array([[np.cos((2*x+1)*u*np.pi/16)*(.5 if u else .353553391) for x in range(8)] for u in range(8)])
ORDER=[]
for s in range(15):
    for k in range(8):
        u=k if s&1 else s-k; v=s-u
        if 0<=u<8 and 0<=v<8: ORDER.append((u,v))
U=np.array([u for u,_ in ORDER]); V=np.array([v for _,v in ORDER]); W=1+.42*(U+V); W[0]=1.
class Thing:
    def __init__(s,cx,cy,cw,ch,ax,ay,w,f): s.cx,s.cy,s.cw,s.ch,s.ax,s.ay,s.w,s.f=cx,cy,cw,ch,ax,ay,w,f
    def bytes(s): return struct.pack('<hhHHHHH',s.cx,s.cy,s.cw,s.ch,s.ax,s.ay,s.w)+(b'' if s.w else struct.pack('<%dI'%(s.cw*s.ch),*s.f))
class Plates:
    def __init__(s,file):
        s.f=open(file,'rb').read(); assert s.f[:4]==b'DRP3'; n,=struct.unpack_from('<I',s.f,4); s.E=[]; s.things={}; s.planes={}
        for i in range(n):
            o=8+44*i; room,fine,off,size=struct.unpack_from('<iiII',s.f,o); rect=struct.unpack_from('<4f',s.f,o+16); mean=struct.unpack_from('<3f',s.f,o+32); s.E.append([room,fine,off,size,rect,mean])
            p=off+size; k,=struct.unpack_from('<I',s.f,p); p+=4; T=[]
            for _ in range(k):
                q=struct.unpack_from('<hhHHHHH',s.f,p); p+=14; F=()
                if not q[6]: F=list(struct.unpack_from('<%dI'%(q[2]*q[3]),s.f,p)); p+=4*q[2]*q[3]
                T.append(Thing(*q,F))
            s.things[room]=T
    def entry(s,room): return next(e for e in s.E if e[0]==room)
    def load(s,room):
        if room in s.planes: return s.planes[room]
        _,fine,off,size,rect,mean=s.entry(room); w,h=struct.unpack_from('<ii',s.f,off); q,packed=struct.unpack_from('<fi',s.f,off+8); raw=zlib.decompress(s.f[off+16:off+16+packed]); o=0; P=[]
        for W_,H_,q_ in ((w,h,q),(w//2,h//2,q*1.5),(w//2,h//2,q*1.5)):
            bw=(W_+7)//8; bh=(H_+7)//8; n=bw*bh; lo=np.frombuffer(raw,np.uint8,n*64,o).astype(np.int32); hi=np.frombuffer(raw,np.uint8,n*64,o+n*64).astype(np.int32); o+=n*128
            c=(lo|hi<<8).astype(np.uint16).astype(np.int16).astype(np.int32).reshape(64,bh,bw).copy(); d=c[0].copy(); d[:,0]=np.cumsum(d[:,0]); c[0]=np.cumsum(d,1); P.append(dict(c=c,q=q_,w=W_,h=H_,bw=bw,bh=bh))
        s.planes[room]=dict(w=w,h=h,q=q,P=P,dirty=False); return s.planes[room]
    @staticmethod
    def pixels(p,y0,y1,x0,x1):
        "blocks y0..y1, x0..x1 as pixels"
        C=np.zeros((y1-y0,x1-x0,8,8)); c=p['c'][:,y0:y1,x0:x1]
        C[:,:,U,V]=np.moveaxis(c,0,2)*p['q']*W; px=np.einsum('yxuv,ui,vj->yxij',C,AT,AT,optimize=True)+128.5; return np.clip(px.transpose(0,2,1,3).reshape((y1-y0)*8,(x1-x0)*8),0,255)
    def image(s,room,box=None):
        "box: x0 y0 x1 y1, in pixels of the painting"
        q=s.load(room); x0,y0,x1,y1=box or (0,0,q['w'],q['h']); R=[]
        for k,p in enumerate(q['P']):
            f=2 if k else 1; X0,Y0,X1,Y1=x0//f,y0//f,-(-x1//f),-(-y1//f); m=1 if k else 0; X0=max(0,X0-m);Y0=max(0,Y0-m);X1=min(p['w'],X1+m);Y1=min(p['h'],Y1+m); bx0,by0,bx1,by1=X0//8,Y0//8,-(-X1//8),-(-Y1//8); a=s.pixels(p,by0,by1,bx0,bx1)
            if k:
                M=np.float32([[2,0,bx0*16-x0+.5],[0,2,by0*16-y0+.5]]); a=cv2.warpAffine(a.astype(np.float32),M,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)-128
            else: a=a[y0-by0*8:y1-by0*8,x0-bx0*8:x1-bx0*8]
            R.append(a)
        y,r,b=R; return np.clip(np.stack([y+b*1.772,y-r*.714-b*.344,y+r*1.402],2),0,255)
    def put(s,room,x,y,im):
        "the picture (BGR, 0..255) at x, y of the painting: even numbers, please"
        q=s.load(room); h,w=im.shape[:2]; assert x%2==y%2==h%2==w%2==0; im=im.astype(np.float64); B,G,R=im[...,0],im[...,1],im[...,2]; Y=.299*R+.587*G+.114*B; cr=(R-Y)/1.402+128; cb=(B-Y)/1.772+128; q['dirty']=True
        for k,(p,a) in enumerate(zip(q['P'],(Y,cr,cb))):
            X0,Y0=x,y
            if k: a=a.reshape(h//2,2,w//2,2).mean((1,3)); X0,Y0=x//2,y//2
            X1,Y1=X0+a.shape[1],Y0+a.shape[0]; bx0,by0,bx1,by1=X0//8,Y0//8,-(-X1//8),-(-Y1//8); t=s.pixels(p,by0,by1,bx0,bx1)-.5; t[Y0-by0*8:Y1-by0*8,X0-bx0*8:X1-bx0*8]=a
            b=(t-128).reshape(by1-by0,8,bx1-bx0,8).transpose(0,2,1,3); C=np.einsum('yxij,ui,vj->yxuv',b,AT,AT,optimize=True)[:,:,U,V]/(p['q']*W); p['c'][:,by0:by1,bx0:bx1]=np.moveaxis(np.clip(np.rint(C),-32000,32000).astype(np.int32),2,0)
    def grow(s,room,rows):
        "so many pixels more at its lower end"
        q=s.load(room); q['dirty']=True
        for k,p in enumerate(q['P']):
            H=p['h']+rows//(2 if k else 1); bh=(H+7)//8; c=np.zeros((64,bh,p['bw']),np.int32); c[:,:p['bh']]=p['c']; c[0,p['bh']:]=-128/p['q']; p['c']=c; p['h'],p['bh']=H,bh
        q['h']+=rows
    def blob(s,room):
        e=s.entry(room)
        if room in s.planes and s.planes[room]['dirty']:
            q=s.planes[room]; raw=b''
            for p in q['P']:
                c=p['c'].copy(); d=c[0].copy(); d[:,1:]=p['c'][0][:,1:]-p['c'][0][:,:-1]; d[1:,0]=p['c'][0][1:,0]-p['c'][0][:-1,0]; c[0]=d; z=c.astype(np.int16).astype(np.uint16).ravel(); raw+=(z&255).astype(np.uint8).tobytes()+(z>>8).astype(np.uint8).tobytes()
            z=zlib.compress(raw,9); a=struct.pack('<iifi',q['w'],q['h'],q['q'],len(z))+z
        else: a=s.f[e[2]:e[2]+e[3]]
        return a,struct.pack('<I',len(s.things[room]))+b''.join(t.bytes() for t in s.things[room])
    def save(s,out):
        head=b''; body=b''; o=8+44*len(s.E); parts=[]
        for e in s.E:
            a,t=s.blob(e[0]); head+=struct.pack('<iiII',e[0],e[1],o,len(a))+struct.pack('<4f',*e[4])+struct.pack('<3f',*e[5]); parts+=[a,t]; o+=len(a)+len(t)
        open(out,'wb').write(b'DRP3'+struct.pack('<I',len(s.E))+head+b''.join(parts))
