# Room 57, left: the plain slab gets blocks, cracks and light edges like the stone beside it. Writes maps.pkl and sides.dat
import sys,types; sys.modules["try2"]=types.ModuleType("try2"); sys.path.insert(0,"../depth")
import pickle,numpy as np,cv2,paint as p
D=p.rooms(); M=pickle.load(open('maps.pkl','rb')); pal,ix=D[57]; w,l,r=M[57]; l=pickle.load(open('57l_old.pkl','rb')) if __import__('os').path.exists('57l_old.pkl') else l; pickle.dump(l,open('57l_old.pkl','wb'))
S=8; B=p.B; h=l.shape[0]; g=pal[l].astype(np.float32); rng=np.random.default_rng(5)
def line(a,b,j): # a broken line, never straight
    n=max(3,int(np.hypot(b[0]-a[0],b[1]-a[1])/5)); t=np.linspace(0,1,n+1)[:,None]; q=np.float32(a)*(1-t)+np.float32(b)*t; q[1:-1]+=rng.normal(0,j,(n-1,2)); return q
V=dict(a=(63,46),b=(39,54),c=(25,37),d=(0,29),e=(31,0),g=(19,91),i=(0,106),h=(45,113),k=(63,141),l=(35,151),o=(52,199),m=(11,167),n=(0,160),p=(15,199),q=(50,88),r=(48,22))
E='ab bc cd ce bg gi gh hk hl lo lm mn mp hq cr'.split()
dark=np.zeros((h*S,B*S),np.float32); lite=dark.copy(); tone=np.zeros_like(dark)
for e in E:
    q=line(V[e[0]],V[e[1]],.55); n=len(q)
    for i in range(n-1):
        t=float(np.clip(.75+.45*np.sin(i*1.1+ord(e[0])*2),.35,1.35))*(1-.7*(i/n) if e in('hq','cr') else 1); a,b=[tuple(np.round(v*S*16).astype(int)) for v in q[i:i+2]]
        cv2.line(dark,a,b,1.,int(max(3,t*S*.8)),cv2.LINE_AA,4); o=np.float32([1.1,1.2]); a,b=[tuple(np.round((v+o)*S*16).astype(int)) for v in q[i:i+2]]; cv2.line(lite,a,b,1.,int(S*.9),cv2.LINE_AA,4)
    m=q[n//2]; cv2.circle(dark,tuple(np.round(m*S).astype(int)),0,0,-1)
for k in 'bcghlm': cv2.circle(dark,tuple(int(v*S) for v in V[k]),int(S*.95),1.,-1,cv2.LINE_AA) # where cracks meet, a little has fallen out
blocks=np.zeros((h*S,B*S),np.uint8); blocks[dark>.3]=1; nn,lab,st,_=cv2.connectedComponentsWithStats(1-blocks,connectivity=4)
for j in range(1,nn): # every block has a tone of its own, lighter towards the light, darker below
    if st[j,4]<S*S*20: continue
    x,y,ww,hh=st[j,:4]; yy,xx=np.mgrid[0:h*S,0:B*S]; s=(lab==j); tone[s]=(rng.uniform(-.07,.07)+.09*((xx-x)/ww-.5)-.12*((yy-y)/hh-.5))[s]
sm=lambda a:cv2.resize(cv2.GaussianBlur(a,(0,0),S*.33),(B,h),interpolation=cv2.INTER_AREA)[...,None]
fade=np.clip((B-1-np.arange(B))/5.,0,1)[None,:,None]; g=cv2.bilateralFilter(g,7,16,5); g*=1+sm(tone)*fade; g+=(np.float32([150,140,225])-g)*sm(lite)*.42*(1-sm(dark)); g=g*(1-sm(dark)*.72)+np.float32([38,26,62])*sm(dark)*.72
nl=p.local(pal,ix[:,::-1],g[:,::-1].clip(0,255))[:,::-1].astype(l.dtype)
cv2.imwrite('/tmp/sut/s57.png',cv2.resize(np.vstack([p.picture(pal,ix,l,r)[:,:260],p.picture(pal,ix,nl,r)[:,:260]]).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)[...,::-1])
M[57]=(w,np.ascontiguousarray(nl),r); pickle.dump(M,open('maps.pkl','wb'))
