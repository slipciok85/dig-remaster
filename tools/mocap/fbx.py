"reads the skeleton and its movement out of a binary FBX file"
import struct,zlib,numpy as np
def parse(f):
    b=open(f,'rb').read(); assert b[:18]==b'Kaydara FBX Binary'; v,=struct.unpack_from('<I',b,23); big=v>=7500; H='<3QB' if big else '<3IB'; hs=25 if big else 13
    def prop(p):
        t=chr(b[p]); p+=1
        if t in 'YCIFDL': f_={'Y':'<h','C':'<?','I':'<i','F':'<f','D':'<d','L':'<q'}[t]; return struct.unpack_from(f_,b,p)[0],p+struct.calcsize(f_)
        if t in 'SR': n,=struct.unpack_from('<I',b,p); return b[p+4:p+4+n],p+4+n
        n,e,c=struct.unpack_from('<3I',b,p); d=b[p+12:p+12+c]; d=zlib.decompress(d) if e else d; return np.frombuffer(d,{'f':'<f4','d':'<f8','l':'<i8','i':'<i4','b':'?'}[t]),p+12+c
    def node(p):
        end,n,_,nl=struct.unpack_from(H,b,p)
        if not end: return None,p+hs
        name=b[p+hs:p+hs+nl].decode(); p+=hs+nl; P=[]
        for _ in range(n): v_,p=prop(p); P.append(v_)
        C=[]
        while p<end:
            c,p=node(p)
            if c is None: break
            C.append(c)
        return (name,P,C),end
    p=27; R=[]
    while p<len(b)-200:
        n,p=node(p)
        if n is None: break
        R.append(n)
    return R
kid=lambda n,k:[c for c in n[2] if c[0]==k]
def eul(r): # XYZ
    x,y,z=np.radians(np.asarray(r,float).T); cx,sx,cy,sy,cz,sz=np.cos(x),np.sin(x),np.cos(y),np.sin(y),np.cos(z),np.sin(z)
    return np.moveaxis(np.array([[cy*cz,cz*sx*sy-cx*sz,cx*cz*sy+sx*sz],[cy*sz,cx*cz+sx*sy*sz,cx*sy*sz-cz*sx],[-sy,cy*sx,cx*cy]]),(0,1),(-2,-1))
T=46186158000.
def skeleton(f,fps=60):
    R=parse(f); O=[n for n in R if n[0]=='Objects'][0]; Cn=[n for n in R if n[0]=='Connections'][0]; M={}; curves={}; nodes={}
    for n in O[2]:
        if n[0]=='Model':
            pr={c[1][0].decode():c[1][4:] for c in kid(kid(n,'Properties70')[0],'P')}; M[n[1][0]]=dict(name=n[1][1].split(b'\0')[0].decode(),t=np.array(pr.get('Lcl Translation',[0,0,0]),float),r=np.array(pr.get('Lcl Rotation',[0,0,0]),float),pre=np.array(pr.get('PreRotation',[0,0,0]),float),post=np.array(pr.get('PostRotation',[0,0,0]),float),s=np.array(pr.get('Lcl Scaling',[1,1,1]),float),parent=None,order=pr.get('RotationOrder',[0])[0],anim={})
        if n[0]=='AnimationCurve': curves[n[1][0]]=(kid(n,'KeyTime')[0][1][0]/T,kid(n,'KeyValueFloat')[0][1][0])
        if n[0]=='AnimationCurveNode': nodes[n[1][0]]={}
    for c in kid(Cn,'C'):
        P=c[1]
        if P[1] in M and P[2] in M: M[P[1]]['parent']=P[2]
        if P[1] in curves and P[2] in nodes: nodes[P[2]][P[3].decode()[-1]]=curves[P[1]]
    for c in kid(Cn,'C'):
        P=c[1]
        if P[1] in nodes and P[2] in M and len(P)>3: M[P[2]]['anim'][P[3].decode()]=nodes[P[1]]
    ts=[k[0] for m in M.values() for a in m['anim'].values() for k in a.values()]; t0=min(k[0] for k in ts); t1=max(k[-1] for k in ts); t=np.arange(t0,t1,1/fps); G={}
    def val(m,key,d): a=m['anim'].get(key,{}); return np.stack([np.interp(t,*a[x]) if x in a else np.full(len(t),d[i]) for i,x in enumerate('XYZ')],1)
    def glob(i):
        if i in G: return G[i]
        m=M[i]; tr=val(m,'Lcl Translation',m['t']); r=eul(m['pre'][None])@eul(val(m,'Lcl Rotation',m['r']))@np.linalg.inv(eul(m['post'][None])); r=r*m['s'][None,None]
        if m['parent'] is not None: pr,pt=glob(m['parent']); G[i]=(pr@r,pt+(pr@tr[...,None])[...,0])
        else: G[i]=(r,tr)
        return G[i]
    return t,{m['name']:glob(i)[1] for i,m in M.items()},{m['order'] for m in M.values()}
