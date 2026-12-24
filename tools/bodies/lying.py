# People drawn for one place only. lying(): the two who lie there as a part of the room (objects 186 and 501), n/lying.png.
# EXTRA: more poses for the packer, (who, 900 and up) -> pictures: 900 Maggie lying, 901-906 Maggie in the web of room 44, n/web.png
import cv2,numpy as np
from troupe import lines,KEYS,GAIN
def key(a):
    if a.shape[2]==4 and a[...,3].min()<100: al=a[...,3].astype(np.float32)/255; return a[...,2::-1].astype(np.float32),al
    a=a[...,2::-1].astype(np.float32).copy(); g=a[...,1]-np.maximum(a[...,0],a[...,2]); al=np.clip(1-(g-40)/110,0,1); a[...,1]=np.minimum(a[...,1],np.maximum(a[...,0],a[...,2])+4); return a,al
def tone(who,c,A,w,h): # the same colours as when they stand, and as soft
    A,c,l,n=lines(who,np.dstack([c*A[...,None],A*255])); l=cv2.medianBlur(l.astype(np.uint8),13)
    t=np.ones_like(c); ok=cv2.erode((A>.95).astype(np.uint8),np.ones((3,3)))>0
    for i,k in enumerate(n):
        m=(l==i)
        if k in GAIN[who]: t[m]=GAIN[who][k]
        else:
            g=m&ok&(np.abs(c-np.float32(KEYS[who][k][0])).max(2)<52)
            if g.sum()>300: t[m]=np.clip((np.float32(KEYS[who][k][1])+5)/(np.median(c[g],0)+5),.7,1.35)
    c=c*cv2.GaussianBlur(t,(0,0),1.); p=np.dstack([c*A[...,None],A*255]).clip(0,255).astype(np.float32)
    s=cv2.resize(p,(round(w*.8),round(h*.8)),interpolation=cv2.INTER_AREA); s=cv2.resize(s,(w,h),interpolation=cv2.INTER_CUBIC); s+=(s-cv2.GaussianBlur(s,(0,0),1.1))*.45; s=s.clip(0,255); s[...,:3]=np.minimum(s[...,:3],s[...,3:]); return s
def lying():
    a,al=key(cv2.imread('n/lying.png',-1)); out=[]
    for who,rows,obj,W,H,x0,x1,y0,y1 in(('brink',slice(0,345),10186,80,32,7.5,78,8,30.5),('mag',slice(345,720),10501,56,24,4,47.5,-.5,20)):
        A=al[rows]; c=a[rows]; ys,xs=np.where(A>.5); b=(slice(ys.min()-2,ys.max()+3),slice(xs.min()-2,xs.max()+3)); s=tone(who,c[b],A[b],round((x1-x0)*4),round((y1-y0)*4))
        if who=='mag': EXTRA['mag',900]=[np.round(s).astype(np.uint8)]
        # what they lie on is darker right below them
        B=16; s=np.pad(s,((B,B),(B,B),(0,0))); sh=cv2.GaussianBlur(np.roll(s[...,3],5,0),(0,0),4.)*.62*(1-s[...,3]/255); s[...,3]+=sh
        out.append((obj,W,H,np.round(s.clip(0,255)).astype(np.uint8),x0-B/4,y0-H-B/4))
    return out
WEB=.15; HEAD={} # how large; where the middle and the top of the head are in the picture
def web():
    a,al=key(cv2.imread('n/web.png',-1)); n_,l,st,_=cv2.connectedComponentsWithStats((al>.5).astype(np.uint8)); b=sorted([i for i in range(1,n_) if st[i,4]>5000],key=lambda i:(st[i,1]>300,st[i,0])); assert len(b)==6
    skin=np.float32([217,135,81]); ink=np.float32([92,42,34])
    def ell(p,x,y,rx,ry): yy,xx=np.mgrid[0:p.shape[0],0:p.shape[1]]; m=np.clip((1-np.hypot((xx-x)/rx,(yy-y)/ry))*min(rx,ry)/1.2+.5,0,1)[...,None]; return p*(1-m)+skin*m
    def line(p,q,wd=1.6): m=np.zeros(p.shape[:2],np.uint8); cv2.polylines(m,[np.int32(np.float32(q)*16)],False,255,1,cv2.LINE_AA,4); m=np.clip(cv2.GaussianBlur(m.astype(np.float32),(0,0),.7)*wd*1.5/255,0,1)[...,None]; return p*(1-m)+ink*m
    for k,i in enumerate(b,901):
        x,y,w,h=st[i,:4]; r=(slice(max(0,y-2),y+h+2),slice(x-2,x+w+2)); A=al*(cv2.dilate((l==i).astype(np.uint8),np.ones((3,3)))); S=[a]
        if k==901: c=line(ell(a,276.5,63.2,6.6,4.8),[(271.5,63.2),(276,62.6),(280,62)]); d=ell(ell(c,267.6,45.8,4.8,2.7),281,45.6,2.9,2.9); d=line(line(d,[(263.4,45.6),(267.5,47),(271.6,46)]),[(278.6,46.4),(281,47.2),(283.4,45.8)]); S=[c,a,d]
        if k==905: c=line(ell(a,685,384.6,6.6,4.9),[(680,384.4),(684.6,383.8),(689,382.6)]); d=ell(c,678,367,4.8,2.8); d=line(d,[(673.8,366.6),(678,368.2),(682,367.4)]); S=[c,a,d]
        EXTRA['mag',k]=[np.round(tone('mag',s[r],A[r],round((w+4)*WEB*4),round(A[r].shape[0]*WEB*4))).astype(np.uint8) for s in S]
        t=np.where(A[r]>.5); top=t[0].min(); hx=t[1][t[0]<top+30]; HEAD[k]=(hx.min()+hx.max())/2*WEB if k!=904 else (262-(x-2))*WEB
SW={}
def swim(): # Low in the water of room 26, n/swim.png, 911-918
    a,al=key(cv2.imread('n/swim.png',-1)); n_,l,st,_=cv2.connectedComponentsWithStats((al>.5).astype(np.uint8)); b=sorted([i for i in range(1,n_) if st[i,4]>5000],key=lambda i:(st[i,1]>360,st[i,0])); assert len(b)==8,len(b)
    for k,i in enumerate(b,911):
        x,y,w,h=st[i,:4]; r=(slice(max(0,y-2),y+h+2),slice(max(0,x-2),x+w+2)); A=al*(cv2.dilate((l==i).astype(np.uint8),np.ones((3,3)))); EXTRA['low',k]=[np.round(tone('low',a[r],A[r],round(A[r].shape[1]*.195*4),round(A[r].shape[0]*.195*4))).astype(np.uint8)]; SW[k]=(w*.195,h*.195); p=EXTRA['low',k][0].astype(np.float32); u=p[...,:3].mean(2,keepdims=True); p[...,:3]=np.minimum((p[...,:3]*.55+u*np.float32([.55,1.25,1.45])*.45)*1.4,p[...,3:]); EXTRA['low',k+10]=[np.round(p).astype(np.uint8)]; SW[k+10]=SW[k] # deep in the water
EXTRA={}
if __name__=='__main__':
    L=lying(); web(); swim(); r=[]
    for q in [o[3] for o in L]+[x for k in range(911,919) for x in EXTRA['low',k]]: s=q.astype(np.float32); f=(s[...,:3]+np.float32([100,70,60])*(1-s[...,3:]/255)).clip(0,255).astype(np.uint8); r.append(cv2.copyMakeBorder(f,0,max(0,250-f.shape[0]),0,8,cv2.BORDER_CONSTANT)[:250])
    a,b=np.hstack(r[:6]),np.hstack(r[6:]); m=max(a.shape[1],b.shape[1]); cv2.imwrite('/tmp/sut/ly.jpg',np.vstack([np.pad(q,((0,0),(0,m-q.shape[1]),(0,0))) for q in(a,b)])[...,::-1]); print(HEAD)
