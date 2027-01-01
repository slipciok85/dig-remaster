import sys; sys.path.insert(0,'/home/claude/work/plates'); from platedit import *
z=np.load('/tmp/tile15.npz'); P,al,D,A,C=[z[k].astype(np.float64) for k in ('P','al','D','A','C')]; K=5; x0,y0=224.,400.; h,w=al.shape
yy,xx=np.mgrid[0:h,0:w]; gx,gy=(xx+.5)/K+x0,(yy+.5)/K+y0
T=np.stack([(A[c][0]*D[...,c]+A[c][1]-C[c][1])/C[c][0] for c in range(3)],2).clip(0,255)
al=al*np.clip((np.where(gy<430.,245.9,246.95)-gx)*K+.5,0,1) # only the shovel, not the man
u=gx-258.4; rng=np.random.default_rng(5)
def noise(s,a): v=cv2.GaussianBlur(rng.normal(0,1,(1,w+80)).astype(np.float32),(0,0),s)[0,40:40+w]; return v/v.std()*a
def soft(v): return np.clip(v,0,1)
base=242.2; foot=441.; edge=foot-.35-.95*np.exp(-((gx-base-.3)/5.)**2)+noise(3.2,.22)[None]+noise(1.4,.12)[None] # the sand it stands in, heaped up a little
a=al*np.clip((edge+.5-gy)*K+.5,0,1)
t=(base-1-gx)/17.; line=foot+1.+(base-gx)*.19; wide=1.25+t*1.; sh=.55*soft(1.3-np.abs(gy-line)/wide)*soft(1.-t)*(t>-.35); sh=cv2.GaussianBlur(sh.astype(np.float32),(0,0),3.)
behind=.45*soft(1.3-np.sqrt(((gx-base+.6)/6.)**2+((gy-foot+.2)/1.5)**2)*1.1); behind=cv2.GaussianBlur(behind.astype(np.float32),(0,0),1.8)
O=P*(1-np.maximum(sh,behind))[...,None]; O=O*(1-a[...,None])+T*a[...,None]
# the heap before it: lighter above, where the light comes from, darker below
low=foot+1.15+noise(4.,.25)[None]-((gx-base-.3)/6.6)**4*1.3; heap=np.clip((gy-edge)*K*.8+.5,0,1)*np.clip((low-gy)*K*.45+.5,0,1)*soft((7.-np.abs(gx-base-.3))/1.4)
grain=cv2.GaussianBlur(rng.normal(0,1,(h,w)).astype(np.float32),(0,0),1.5,sigmaY=.8); grain/=grain.std(); mean=P[int((foot-y0)*K)-6:int((foot-y0)*K)+14,int((base-7-x0)*K):int((base+7-x0)*K)].mean((0,1))
v=np.interp((gy-edge)/np.maximum(low-edge,.3),(0.,.25,.6,1.),(1.16,1.04,.90,.80))+grain*.03; O=O*(1-heap[...,None])+(mean*.45+P*.55)*v[...,None]*heap[...,None]
for cx_,cy_,r in ((235.6,442.6,.34),(249.0,442.6,.38),(245.6,443.6,.30)):
    d=np.sqrt((gx-cx_)**2+((gy-cy_)*1.3)**2)/r; m=.8*soft((1.15-d)*2.); s=soft((1.3-np.sqrt((gx-cx_+.35)**2+((gy-cy_-.3)*1.5)**2)/r)*1.3)*.4; O=O*(1-s*(1-m))[...,None]; O=O*(1-m[...,None])+P*np.clip(1.12-(gy-cy_)/r*.22,.7,1.3)[...,None]*m[...,None]
O=np.clip(O,0,255); cv2.imwrite('/tmp/tile15.png',np.hstack([P,O]).astype(np.uint8)); np.save('/tmp/tile15.npy',O)
v=np.stack([C[c][0]*O[...,c]+C[c][1] for c in range(3)],2).clip(0,255); f=z['f']; cv2.imwrite('/tmp/tile15v.png',np.hstack([cv2.resize(q.astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC) for q in (f.clip(0,255),v)]))
