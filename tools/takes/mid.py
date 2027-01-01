"in-between drawings: mid.between([(a, b, t)]) with a, b h x w x 4 cut out -> list of the same"
import numpy as np,cv2,subprocess,struct
MODEL='/home/claude/work/rife/rife-ncnn-vulkan-20221029-ubuntu/rife-v4.6'
score=[]
def pre(p): p=p.astype(np.float32); return np.round(np.dstack([p[...,:3]*p[...,3:]/255,p[...,3]])).astype(np.uint8)
def own(a,b):
    "how much greener than anything else a spot may be: as much as what he holds is in one of the two drawings, the crystals. Mostly nothing"
    m=None
    for q in (a,b):
        c=q[...,:3].astype(np.float32); e=np.where(q[...,3]>200,c[...,1]-np.maximum(c[...,0],c[...,2]),0)
        if (e>18).sum()>40: e=np.where(e>10,e,0); m=e if m is None else np.maximum(m,e)
    return None if m is None else cv2.GaussianBlur(cv2.dilate(m,np.ones((61,61),np.uint8)),(0,0),6)
def crisp(r,may=None):
    "half of him is not there: he is, or he is not"
    r=r.astype(np.float32); al=r[...,3]/255; c=np.where(al[...,None]>.03,r[...,:3]/np.maximum(al[...,None],.03),0).clip(0,255); a=np.clip((al-.5)*2+.5,0,1); a=np.where(a<.05,0,a); n,l,st,_=cv2.connectedComponentsWithStats((a>0).astype(np.uint8),connectivity=8); ok=np.zeros(n,bool); ok[1:]=st[1:,4]>90; a=np.where(ok[l],a,0); c[...,1]=np.minimum(c[...,1],np.maximum(c[...,0],c[...,2])+2+(0 if may is None else may)); return np.round(np.dstack([c,a*255])).clip(0,255).astype(np.uint8)
def between(J,threads=2,less=1):
    "less 2 or 4: the network sees them that much smaller, and finds what goes far"
    if not J: return []
    h,w=J[0][0].shape[:2]; less=max(less,4) if h*w>1100000 else max(less,2) if h*w>430000 else less # it takes too much memory otherwise
    q=subprocess.Popen(['/home/claude/work/drawn/tool/mid',MODEL,str(threads),str(less)],stdin=subprocess.PIPE,stdout=subprocess.PIPE); q.stdin.write(struct.pack('<2i',w,h)); R=[]; score.clear()
    for a,b,t in J:
        q.stdin.write(b'\x01'+pre(a).tobytes()+pre(b).tobytes()+struct.pack('<f',t)); q.stdin.flush(); r=q.stdout.read(w*h*4+4); assert len(r)==w*h*4+4,'no picture'; R.append(crisp(np.frombuffer(r[:-4],np.uint8).reshape(h,w,4),own(a,b))); score.append(struct.unpack('<f',r[-4:])[0])
    q.stdin.write(b'\x00'); q.stdin.close(); q.wait(); return R
_dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def gray(q): return (q[...,:3].astype(np.float32)*(q[...,3:]/255.)@np.float32((.3,.55,.15))+(255-q[...,3])*.45).clip(0,255).astype(np.uint8)
def soft(a,b,us):
    "between two drawings that are nearly the same: each of them bent towards the other one"
    A,B=gray(a),gray(b); f=cv2.GaussianBlur(_dis.calc(A,B,None),(0,0),2.5); g=cv2.GaussianBlur(_dis.calc(B,A,None),(0,0),2.5); h,w=A.shape; X,Y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); pa=a.astype(np.float32); pa[...,:3]*=pa[...,3:]/255.; pb=b.astype(np.float32); pb[...,:3]*=pb[...,3:]/255.; o=[]
    for u in us:
        # what is seen at a spot in the middle comes from here in the first one, and from there in the second one
        p=cv2.remap(pa,X-u*f[...,0],Y-u*f[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT); q=cv2.remap(pb,X-(1-u)*g[...,0],Y-(1-u)*g[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT); m=p*(1-u)+q*u; m[...,3]=m[...,3].clip(0,255); al=np.maximum(m[...,3:],1.); r=np.concatenate([(m[...,:3]*255./al),m[...,3:]],-1); o.append(r.clip(0,255).round().astype(np.uint8))
    return o
