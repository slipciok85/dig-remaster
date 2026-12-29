"the small shuttle fits the big painting right up to the edges where that ends: what goes on below and above it is bent so that lines meet"
import cv2,numpy as np
F='/home/claude/work/testdata/dig-space.png'; B='/home/claude/work/space/dig-space_before_seam.png'
import os
if not os.path.exists(B): open(B,'wb').write(open(F,'rb').read())
I=cv2.imread(B,-1); s=I[:1024,1024:].astype(np.float32); P=cv2.imread('/home/claude/work/plate/hd/2.png').astype(np.float32)
mx,my,H=136.400,104.667,199.344; Y,X=np.mgrid[:1024,:1024].astype(np.float32); rx=mx+(X+.5-512)/512*H/.8333; ry=my+(Y+.5-512)/512*H
p=cv2.remap(cv2.GaussianBlur(P,(0,0),1.1),rx*6-.5,ry*6-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); inside=(ry>.3)&(ry<199.7)&(rx>1)
top,bot=245,755; c=np.arange(1024.)
# how far the lines miss each other there, measured
eb=np.interp(c,(312,330,380,420,440,460,480,505,518,800,880,893),(14,14,-2,-4,1,7,6,2,-1,-1,1,3)); et=np.interp(c,(428,440,455),(-11,-9,-8)); k=lambda v,w:cv2.GaussianBlur(v.reshape(1,-1).astype(np.float32),(0,0),w).ravel(); eb,et=k(eb,5),k(et,5)
D=np.zeros((1024,1024,2),np.float32); r=lambda t:t*t*(3-2*t)
for y in range(1024):
    if y>=bot: D[y,:,0]=eb*r(np.clip(1-(y-bot)/60.,0,1))
    elif y>bot-30: D[y,:,0]=eb*np.clip(1-(bot-y)/30.,0,1)
    elif y<=top: D[y,:,0]=et*np.clip(1-(top-y)/140.,0,1)
    elif y<top+20: D[y,:,0]=et*np.clip(1-(y-top)/20.,0,1)
q=cv2.remap(s,X+D[...,0],Y+D[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255)
w=np.minimum(np.clip(Y-top+1,0,1),np.clip(bot+1-Y,0,1))*np.clip((rx-14)/12,0,1); a=q[...,3:]/255; w=(w[...,None]*np.where(a>.97,1,0)); w=cv2.GaussianBlur(w.astype(np.float32),(0,0),.8)[...,None]

z=cv2.GaussianBlur
lum_=lambda v,y0,y1:np.stack([k(v[y0:y1,:,n].mean(0),14) for n in range(3)],-1)
gain=np.clip((lum_(p,bot-8,bot)+12)/(lum_(q,bot+1,bot+9)+12),.8,1.25); gain[:300]=gain[905:]=1; gain=np.stack([k(gain[:,n],8) for n in range(3)],-1)
for y in range(bot,bot+90): q[y,:,:3]*=1+(gain-1)*r(1-(y-bot)/90.)
q[...,:3]=q[...,:3]*(1-w)+p*a*w; q[...,:3]=np.minimum(q[...,:3],q[...,3:]+.5)
I[:1024,1024:]=q.round().astype(np.uint8); os.remove(F); cv2.imwrite(F,I)
def show(v): c=v.copy(); c[bot-0:,:]=c[bot-0:,:]; return c
mix=lambda v:np.where((Y<=bot)[...,None]&(Y>=top)[...,None]&(rx>1)[...,None]&(v[...,3:]>128),p,v[...,:3])
a_,b_=mix(s),mix(q); Z=lambda v:np.vstack([cv2.resize(v[660:860,180:960],None,fx=2,fy=2),cv2.resize(v[190:330,180:960],None,fx=2,fy=2)]); cv2.imwrite('/tmp/v.png',np.vstack([Z(a_),Z(b_)]))
