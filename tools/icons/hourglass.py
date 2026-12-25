# the hourglass of the cursor: the frame, and the sand in twelve steps
import cv2,numpy as np,os
D=os.path.dirname(os.path.abspath(__file__)); N=12; S=192
def pictures():
    b=cv2.imread(D+'/hourglass.png')[...,::-1].astype(np.float32); h,w=b.shape[:2]
    g=b[...,1]-np.maximum(b[...,0],b[...,2]); al=np.clip(1-(g-20)/170,0,1); b[...,1]=np.where(al<.999,np.minimum(b[...,1],np.maximum(b[...,0],b[...,2])),b[...,1])
    al[(g>20)&(al>.5)&(b[...,2]>150)]=1 # the cyan line of the glass is no background
    cx=512; dark=(b[...,2]<75)&(b[...,0]<40)&(b[...,1]<60)&(al>.9)
    half=np.zeros(h) # the inside of the glass, line by line
    for y in range(200,805):
        x=cx
        while x<w-1 and b[y,x,1]<95 and al[y,x]>.9: x+=1
        half[y]=max(0,x-cx-7)
    half[196:200]=half[200]; k=np.hanning(9); k/=k.sum(); half=np.convolve(half,k,'same'); neck=int(200+np.argmin(half[210:800])+10)
    yy,xx=np.mgrid[:h,:w].astype(np.float32); dx=np.abs(xx-cx); inside=np.clip(half[:,None]-dx+.5,0,1); rng=np.random.default_rng(4)
    grain=cv2.GaussianBlur(rng.normal(0,1,(h,w)).astype(np.float32),(0,0),2.2); grain/=grain.std()
    top=[y for y in range(270,neck)]; v=np.cumsum([half[y]**2 for y in top][::-1])[::-1]; full=v[0]
    bot=[y for y in range(neck,805)]; u=np.cumsum([half[y]**2 for y in bot][::-1])[::-1]
    out=[]
    for n in range(N):
        p=n/(N-1); left=full*(1-p); ya=top[int(np.argmin(np.abs(v-left)))] if p<1 else neck
        yb=bot[int(np.argmin(np.abs(u-full*p)))] if p>0 else 805
        dip=14*(1-dx/np.maximum(half[ya],20)); s1=(yy>ya+np.where(p>0,dip,0))&(yy<neck+2) # it sinks in the middle
        pile=yb-20*min(1,p*6)+np.clip(dx/160,0,1)*46*min(1,p*6); s2=(yy>pile)&(yy<806)
        s=np.maximum(s1&(p<1),s2&(p>0)).astype(np.float32)*inside
        if 0<=p<1: s=np.maximum(s,((dx<4.5)&(yy>neck-6)&(yy<pile+6)).astype(np.float32)*.95)
        s=cv2.GaussianBlur(s,(0,0),1.1); edge=np.exp(-np.abs(yy-np.where(yy<neck,ya+dip,pile))/9)
        lum=.80+.07*grain+.42*edge-.28*(dx/np.maximum(half[:,None],1))**2
        c=np.dstack([255*lum,188*lum,84*lum]).clip(0,255); out.append(np.dstack([c*s[...,None],255*s]))
    f=np.dstack([b*al[...,None],al*255]); crop=lambda a:cv2.resize(a[0:1024,0:1024],(S,S),interpolation=cv2.INTER_AREA).clip(0,255).round().astype(np.uint8)
    # what shines on the glass lies over the sand
    shine=np.clip((b.max(2)-60)/140,0,1)*(inside>.5)*.55; sh=np.dstack([b*shine[...,None],255*shine])
    out=[o*(1-sh[...,3:]/255)+sh*(o[...,3:]/255) for o in out]
    return [crop(f)]+[crop(o) for o in out]
if __name__=='__main__':
    P=pictures(); r=[]
    for n in range(12):
        z=np.full((S,S,3),(60,50,70),np.float32)
        for a in (P[0],P[1+n]): z=a[...,:3]+z*(1-a[...,3:]/255.)
        r.append(z)
    v=np.vstack([np.hstack(r[:6]),np.hstack(r[6:])]); cv2.imwrite('/tmp/q.png',v[...,::-1])
