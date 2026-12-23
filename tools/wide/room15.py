import sys; sys.path[:0]=['/tmp/st','/home/claude/work/wide','/home/claude/work/depth']
import os; os.chdir('/home/claude/work/wide')
import numpy as np,cv2,pickle,struct,paint as p
d=open('/tmp/dump/15_0.raw','rb').read(); w,h=struct.unpack('<2i',d[:8]); pic=np.frombuffer(d[784:],np.uint8).reshape(h,w); pal=p.Pal(np.frombuffer(d[16:784],np.uint8).reshape(256,3),pic); ix=(np.arange(h)[:,None]*1024+np.arange(w)[None]).astype(np.int32)
P=cv2.imread('room15_eleven.png')[:,:,::-1].astype(np.float32); s=1.25; HOR=402*s; H0=393   # horizon there and here
UP,DN=.667,.80
def strip(x0,x1,n):
    "columns x0..x1 (of 1024) as n columns, rows of the room"
    X=np.tile(np.linspace(x0*s,x1*s,n,False,dtype=np.float32)+.5*(x1-x0)*s/n,(h,1)); y=np.arange(h,dtype=np.float32)-H0; Y=HOR+np.where(y<0,y/UP,y/DN)*s
    big=cv2.GaussianBlur(P,(0,0),.55*s); return cv2.remap(big,X,np.tile(Y[:,None],(1,n)).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
B=64; S0=250
def rockcut(x0,x1,n):
    g=strip(x0,x1,n); lum=g.mean(-1); ref=strip(*((800,900) if x0>500 else (150,260)),60); t=cv2.GaussianBlur(ref.mean((1,2))[:,None].astype(np.float32),(1,31),0)
    Y=np.arange(h)[:,None]; rk=((lum<t*.80)&(Y>318)&(Y<486)).astype(np.uint8); rk=cv2.morphologyEx(rk,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); rk=cv2.morphologyEx(rk,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); n_,lab,st,_=cv2.connectedComponentsWithStats(rk); k=1+np.argmax(st[1:,4]); return g,(lab==k)
def side(right):
    f=ix if right else ix[:,::-1].copy(); edge=pal[f[:,-42:-2]].astype(np.float32)
    # seen as right side: the join is at column 0
    if right: g,rk=rockcut(896,1022,84); bg=strip(800,896,B); ref=strip(800,900,60); a,b_,dy=438,474,10
    else: g,rk=rockcut(0,168,112); g,rk=g[:,::-1].copy(),rk[:,::-1].copy(); bg=strip(150,246,B)[:,::-1].copy(); ref=strip(150,260,60); a,b_,dy=386,440,4
    m=lambda a: cv2.GaussianBlur(a.mean(1,keepdims=True),(1,31),0)
    off=m(edge)-m(ref); con=np.clip((edge.std((1,2))+3)/(ref.std((1,2))+3),.8,1.3); con=cv2.GaussianBlur(con[:,None].astype(np.float32),(1,41),0)[...,None]
    q=(bg-m(ref))*con+m(ref)+off; j=p.join(pal,f,q.clip(0,255),reach=26)
    # the rock lies over what is cut off at the edge; elsewhere its outline draws back from the join
    g=np.roll(g,dy,0); rk=np.roll(rk,dy,0); Y=np.arange(h).astype(np.float32); c0=(17 if right else 24)
    at=int(np.median(rk[a+8:b_-6].argmax(1)))+c0; r=g[:,at:at+B]; al=rk[:,at:at+B].astype(np.float32); print('rock from',at,al.shape)
    rg=np.random.default_rng(5); no=cv2.GaussianBlur(rg.normal(0,1,(h,1)).astype(np.float32),(1,5),0)[:,0]; no/=no.std()
    want=np.where(Y<a,np.sqrt(np.maximum(a-Y,0))*2.3+(a-Y)*.12,np.where(Y>b_,(Y-b_)*1.1,-3))+np.where((Y>a-3)&(Y<b_+2),0,no*.9)
    al=al*np.clip(np.arange(B)[None]-want[:,None]+.5,0,1)
    r=r*(1-.55*np.exp(-np.clip(np.arange(B)[None]-want[:,None],0,30)/2.5)*((Y<a)|(Y>b_))[:,None])[...,None]
    al=np.clip(cv2.GaussianBlur(al,(0,0),.6)*1.6-.4,0,1)[...,None]; r=r*np.array([1.12,1.0,1.22])+np.array([6,2,10])
    shade=cv2.GaussianBlur(np.roll(al[...,0],3,0),(0,0),4)[...,None]*(np.arange(h)[:,None,None]>430)*.35
    y=j*(1-shade)*(1-al)+r*al
    # the sky: the room's own way
    sky=p.half(pal,f[:S0+40],guess=np.concatenate([edge[:S0+40,::-1],edge[:S0+40,:24]],1)[:,:B]) if True else None
    return f,y.clip(0,255),sky
C=pickle.load(open('maps.pkl','rb')); out=[]
for right in(0,1):
    f,y,sky=side(right); c=p.local(pal,f,y,easy=1.6)
    # where the ridge begins: sky above it
    j=pal[c].astype(np.float32); a=y.mean(-1)-pal[np.where(sky>=0,sky,sky)].astype(np.float32).mean(-1)[:1]*0
    lum=cv2.GaussianBlur(y.astype(np.float32),(1,5),0); ridge=np.zeros(B,int)
    for x in range(B):
        v=lum[:,x,0]; t=.52*v[296:304].mean(); k=296
        while k>225 and v[k-1]>t: k-=1
        ridge[x]=k
    ridge=cv2.medianBlur(ridge.astype(np.float32)[None],5)[0].astype(int)
    for x in range(B): c[:min(ridge[x],S0+39),x]=sky[:min(ridge[x],S0+39),x]
    print('side',right,'ridge',ridge[::8],'seam',p.seam(pal,f,c)); out.append(c)
l,r=np.ascontiguousarray(out[0][:,::-1]),out[1]; pickle.dump((w,l,r),open('/tmp/r15.pkl','wb'))
v=p.picture(pal,ix,l,r)[:,:,::-1]; cv2.imwrite('/tmp/a.png',cv2.resize(v,None,fx=2,fy=2,interpolation=0))
