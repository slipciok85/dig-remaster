# the crew in its helmets, cut from the painted suits: 332 Low, 333 Maggie, 334 Brink. python3 suits.py
import cv2,numpy as np,struct,zlib,os,sys
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,'/home/claude/work/probka')
from net import load,up; NET=load()
def big(a): return up(NET,a[...,::-1])[...,::-1]
N=432; X,Y,D=56,78,134
def quant(a,n):
    q=a.reshape(-1,3).astype(np.float32); s=q[np.random.default_rng(1).choice(len(q),40000)]; _,_,c=cv2.kmeans(s,n,None,(3,24,.5),1,cv2.KMEANS_PP_CENTERS); c=np.clip(np.round(c),0,255); out=np.zeros(len(q),np.int32)
    for i in range(0,len(q),100000): out[i:i+100000]=((q[i:i+100000,None]-c[None])**2).sum(2).argmin(1)
    return c[out].reshape(a.shape).astype(np.uint8)
yy,xx=np.mgrid[0:N,0:N].astype(np.float32); space=np.dstack([38-14*yy/N,22-9*yy/N,14-6*yy/N])+0.
rng=np.random.default_rng(4)
for _ in range(46): x,y,r,b=rng.integers(0,N),rng.integers(0,N),rng.random()*.9+.5,rng.random()*150+60; space+=np.exp(-((xx-x)**2+(yy-y)**2)/(2*r*r))[...,None]*b
sheet=[]
for k,n in enumerate(('low','mag','brink')):
    C=[]
    for f in (n,n+'_open',n+'_blink'):
        a=cv2.imread('/home/claude/work/suit/'+f+'.png')[Y-4:Y+D+4,X-4:X+D+4]; g=big(a).astype(np.float32); g=g[16:-16,16:-16]; g=cv2.resize(g,(N,N),interpolation=cv2.INTER_AREA)
        e=g[...,1]-np.maximum(g[...,0],g[...,2]); al=np.clip(1-(e-30)/70,0,1)[...,None]; g[...,1]=np.minimum(g[...,1],np.maximum(g[...,0],g[...,2])+6); C.append((g*al+space*(1-al)).clip(0,255).astype(np.uint8))
    cv2.imwrite('/tmp/suit_%s.png'%n,np.hstack(C))
    base=quant(C[0],160).astype(np.float32); mean=lambda a,b:cv2.GaussianBlur(np.abs(a.astype(int)-b).max(2).astype(np.float32),(0,0),2.5)
    def mask(i,y0,y1,x0=.27,x1=.73):
        g=mean(C[i],C[0]); g[:int(y0*N)]=0; g[int(y1*N):]=0; g[:,:int(x0*N)]=0; g[:,int(x1*N):]=0
        c,l,st,_=cv2.connectedComponentsWithStats((g>12).astype(np.uint8)); m=np.isin(l,[j for j in range(1,c) if st[j,4]>60]).astype(np.uint8); return cv2.GaussianBlur(cv2.dilate(m,np.ones((9,9),np.uint8)).astype(np.float32),(0,0),2.5)[...,None]
    M=mask(1,.58,.84); soft=lambda a,b,c,d:(cv2.GaussianBlur(((xx>a*N)&(xx<b*N)&(yy>c*N)&(yy<d*N)).astype(np.float32),(0,0),5))[...,None]; Mh=soft(.355,.625,.635,.775); B=mask(2,.38,.62); ys,xs=np.where(M[...,0]>.05); x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    # half open: the open mouth pressed together towards the line between the lips
    c=.705*N; w=np.exp(-((yy-c)/(.055*N))**2); my=(c+(yy-c)*(1+.75*w)).astype(np.float32); half=cv2.remap(C[1],xx,my,cv2.INTER_LINEAR)
    out=[base.astype(np.uint8)]
    for im,m in ((half,Mh),(C[1],M),(C[2],B)): q=quant(im,160).astype(np.float32); out.append(np.where(m<.01,base,base*(1-m)+q*m+.5).astype(np.uint8))
    ys,xs=np.where(B[...,0]>.05); e=(xs.min(),ys.min(),xs.max()+1,ys.max()+1)
    d=[np.diff(out[0][...,::-1].astype(np.int16),axis=1,prepend=0)&255]+[(o[...,::-1].astype(np.int16)-out[0][...,::-1])&255 for o in out[1:]]
    z=zlib.compress(b''.join(v.astype(np.uint8).tobytes() for v in d),9); open('%d.bin'%(332+k),'wb').write(struct.pack('<7HI',N,N,4,*map(int,e),len(z))+z); print(n,(x0,y0,x1,y1),e,len(z)); sheet.append(np.hstack(out))
cv2.imwrite('/tmp/v.png',cv2.resize(np.vstack(sheet),None,fx=.75,fy=.75,interpolation=cv2.INTER_AREA))
