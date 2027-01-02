"""python3 simplefaces.py   plain mouths and lids for those in helmets, drawn into their own faces: nothing of the jaw, the skin or the outline changes.
-> suitpatches.pkl {(person, sight, state): (x, y, h x w x 5)}: 1 half open, 2 eyes shut, 3 open, 4 round; a shut mouth is the one that is drawn"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,pickle,os
from mouths import pre,FW,FH
K=8
BARE={('low','side'):dict(eyes=((64.5,56.2,5.5,3,0),)),('maggie','side'):dict(eyes=((69.5,58.2,7,3.4,0),),m=(50,82,6.5,1),own=(47,79,62,88),edge=48.5)} # without a helmet
# mouth: middle, half its width, tilt; 'own' what is covered of the drawn one (x0,y0,x1,y1); eyes: middle, half width, half height, tilt of the lashes
FACE={('low','front'):dict(m=(65,82.5,9,0),own=(51,77,79,89),eyes=((49.5,56,8,3.6,1),(79.5,56.2,8,3.6,-1))),
 ('low','slant'):dict(m=(57.5,82,8,0),own=(47.5,76.5,71,87),eyes=((71,55.6,8,3.6,-.6),(49.5,55.6,3,2.4,.5))),
 ('low','side'):dict(m=(54,80.5,7.5,0),own=(54,77,65,82),eyes=((60.5,56.6,5.5,3,0),),side=1),
 ('brink','front'):dict(m=(65,86,9.5,0),own=(50,81,80,92),eyes=((49,60.3,8,3.8,1),(80,60.6,8.5,3.8,-1))),
 ('brink','slant'):dict(m=(58,78.5,8.5,0),own=(48.5,73.5,72.5,83.5),eyes=((67.5,53.8,8,3.8,-.6),)),
 ('brink','side'):dict(m=(51.5,76,7.5,0),own=(52,72.5,63,78),eyes=((63.5,51,6,3.4,0),),side=1),
 ('maggie','front'):dict(m=(63.5,84,7.5,0),own=(52,79,75,89),eyes=((48.5,59,7.5,3.8,1),(79.5,59.4,8.5,4,-1)),lips=1),
 ('maggie','slant'):dict(m=(61.2,86.3,5.8,.5),own=(53.5,81.5,70.5,91.5),eyes=((72,60,7.5,3.9,-.6),(52.3,60,2.6,2.6,.4)),lips=1),
 ('maggie','side'):dict(m=(49,84,6.5,2),own=(47.5,80,61,90),eyes=((66.5,60.4,7,3.6,0),),side=1,lips=1,edge=46.)}
def chart(F={}):
    "the mouths as they were drawn: (row, column) -> colours, cover, the opening; each cut to itself. Rows: a man, a woman; columns: front half open, open, aslant half open, open"
    if F: return F
    from scipy import ndimage as nd
    I=cv2.cvtColor(cv2.imread('/home/claude/work/drawn/t/mouths_el.png'),cv2.COLOR_BGR2RGB).astype(np.float32); h,w=I.shape[0]//2,I.shape[1]//4
    for r in (0,1):
        for c in range(4):
            a=I[r*h:(r+1)*h,c*w:(c+1)*w]; bg=np.median(a.reshape(-1,3),0); d=np.abs(a-bg).max(2); ink=(a.max(2)<110)|(d>70); l,n=nd.label(cv2.dilate(ink.astype(np.uint8),np.ones((3,3)))); b=1+np.argmax(np.bincount(l.ravel())[1:]); m=nd.binary_fill_holes(l==b); m=nd.binary_erosion(m,iterations=1)
            dark=cv2.morphologyEx(((a.max(2)<95)&m).astype(np.uint8),cv2.MORPH_OPEN,np.ones((7,7),np.uint8))>0; white=(a.min(2)>165)&m; white=cv2.morphologyEx(white.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))>0; pts=np.argwhere(dark|white)[:,::-1].astype(np.int32); o=np.zeros(m.shape,np.uint8); cv2.fillConvexPoly(o,cv2.convexHull(pts),1); o=(o>0)&m
            ys,xs=np.nonzero(m); y0,y1,x0,x1=ys.min()-6,ys.max()+7,xs.min()-6,xs.max()+7; oy=np.nonzero(o)[0]; F[r,c]=(a[y0:y1,x0:x1],m[y0:y1,x0:x1].astype(np.float32),cv2.dilate(o.astype(np.uint8),np.ones((5,5),np.uint8))[y0:y1,x0:x1].astype(np.float32),bg)
    return F
def mouth(g,who,c,cx,cy,w,tall,skin,left=None):
    "lays one of them on the face g: w wide, its corners at the height cy; left: where the outline of a profile is"
    a,m,o,bg=chart()[who,c]; h_,w_=m.shape; kx=w/(w_-12); ky=kx*tall; X0=(cx-w/2 if left is None else left)-6*kx; col=np.nonzero(m[:,-16:].any(1))[0] if 0 else None; yc=np.nonzero(m[:,int(w_*.9)])[0].mean()
    K_=6; M=np.float32([[kx*K_,0,X0*K_],[0,ky*K_,(cy-yc*ky)*K_]]); warp=lambda q:cv2.resize(cv2.warpAffine(q,M,(FW*K_,FH*K_),flags=cv2.INTER_AREA),(FW,FH),interpolation=cv2.INTER_AREA)
    tone=a*(skin/bg); k=(1.0 if who else .78 if c in (0,2) else .5); k=(o*(1-k)+k)*m; P=warp(tone*k[...,None]); A=warp(k)[...,None]; return g*(1-A)+P
def big(): return np.zeros((FH*K,FW*K),np.uint8)
def P(q): return np.round(np.array(q,np.float32)*K*16).astype(np.int32)
def fill(q): m=big(); cv2.fillPoly(m,[P(q)],255,cv2.LINE_AA,4); return down(m)
def line(q,w): m=big(); cv2.polylines(m,[P(q)],False,255,max(1,round(w*K)),cv2.LINE_AA,4); return down(m)
def down(m): return cv2.resize(m,(FW,FH),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]/255
def on(f,m,c): return f*(1-m)+np.float32(c)*m
def shape(cx,cy,w,up,low,tilt,n=40):
    "a mouth: gently curved above, rounder below"
    t=np.linspace(-1,1,n); a=np.stack([cx+t*w,cy-up*(1-t**2)**.8+tilt*t],1); b=np.stack([cx-t*w,cy+low*(1-t**2)**.62-tilt*t],1); return a,np.vstack([a,b])
def base(p,s,suit,F={}):
    "the face of the first drawing, as the patches count"
    from mouths import face
    if (p,s,suit) not in F:
        if not suit: B=np.load('out/%s_%s.npz'%(p,s)); F[p,s,suit]=face(B['idle_D'][0],B['box'],*B['idle_J'][0,33,:2])
        else:
            Z=np.load('out/%ssuit_%s.npz'%(p,s)); M=np.load('av1/%ssuit_%s.idle.face.npz'%(p,s))['F'][0]; b=Z['box']
            F[p,s,suit]=cv2.warpAffine(pre(Z['steer_D'][0]),np.float32([[M[0,0],M[0,1],M[0,2]+M[0,0]*b[0]+M[0,1]*b[1]],[M[1,0],M[1,1],M[1,2]+M[1,0]*b[0]+M[1,1]*b[1]]]),(FW,FH),flags=cv2.INTER_CUBIC)
    return F[p,s,suit]
def run(p,s,suit=True):
    f=base(p,s,suit).astype(np.float32).clip(0,255); rgb,al=f[...,:3],f[...,3:]; F=FACE[p,s] if suit else {**FACE[p,s],**BARE.get((p,s),{})}; lum=rgb@np.float32((.3,.55,.15))
    skinny=(rgb[...,0]>200)&(rgb[...,0]-rgb[...,2]>70)&(lum>120)&(al[...,0]>250); skin=np.median(rgb[skinny],0); dark=np.float32((74,30,24)) if p!='maggie' else np.float32((66,26,30))
    solid=cv2.erode((al[...,0]>250).astype(np.uint8),np.ones((3,3),np.uint8)); out={}
    x0,y0,x1,y1=F['own'] if suit else np.add(F['own'],(-4,-2.5,5,2.5)); cx,cy,w,tilt=F['m']; lips=np.float32((158,66,62)); side=F.get('side')
    edge_=None
    if side: # where the outline of the profile is
        R_=[]
        for y in range(int(cy)-2,int(cy)+5):
            k_=[x for x in range(int(cx)-12,int(cx)+14) if rgb[y,x,0]>185 and rgb[y,x,0]-rgb[y,x,2]>60 and al[y,x,0]>240 and rgb[y,x+3,0]>185]
            if k_: R_.append(k_[0])
        edge_=F['edge'] if 'edge' in F else float(np.median(R_))
    # without the drawn mouth: skin from what lies around it
    hole=np.zeros((FH,FW),np.float32); cv2.ellipse(hole,(P((((x0+x1)/2,(y0+y1)/2),))[0]//K).tolist(),(P((((x1-x0)/2,(y1-y0)/2),))[0]//K).tolist(),0,0,360,1,-1,cv2.LINE_AA,4)
    if side: hole*=np.clip(np.arange(FW)[None]-edge_-1,0,1)
    notskin=((np.abs(rgb-skin).max(2)>20)&(hole>.3)).astype(np.uint8); notskin=cv2.dilate(notskin,np.ones((3,3),np.uint8))*(hole>.02); bare=cv2.inpaint(rgb.clip(0,255).astype(np.uint8),(notskin*255).astype(np.uint8),4,cv2.INPAINT_TELEA).astype(np.float32)
    bare=rgb*(1-hole[...,None])+bare*hole[...,None]; cover=cv2.GaussianBlur(cv2.dilate(hole,np.ones((3,3),np.uint8)),(0,0),.8)
    if not suit: # his films move the lips too: all that they reach is covered
        cover=np.zeros((FH,FW),np.float32); cv2.ellipse(cover,(int((x0+x1)/2),int((y0+y1)/2+2)),(int((x1-x0)/2+4),int((y1-y0)/2+5)),0,0,360,1,-1); cover=cv2.GaussianBlur(cover,(0,0),1.2); out[0]=(rgb.copy(),cover)
    fem=int(p=='maggie'); W={'front':(23,19.5),'slant':(19,16.5),'side':(13.5,12.5)}[s]; W=[q*(.84 if fem else 1) for q in W]; v=0 if s=='front' else 2
    for k,(c,wide,tall) in {1:(v,W[0],.92),3:(v+1,W[1],.80),4:(v+1,W[1]*.8,.62)}.items(): out[k]=(mouth(bare.copy(),fem,c,cx,cy-(.5 if k==1 else 0),wide,tall,skin,None if edge_ is None else edge_-1.2),cover)
    # the eyes: the upper lid comes down over them, half way and all the way. Brow and the rest stay as they are
    for k,down_ in ((5,.50),(2,1.)):
        g=rgb.copy(); cov=np.zeros((FH,FW),np.float32)
        for (ex,ey,ew,eh,t) in F['eyes']:
            u=np.linspace(-1,1,30); arch=1-u**2; up=np.stack([ex+u*ew,ey-eh*arch],1); lo=np.stack([ex+u*ew,ey+eh*arch],1); edge=np.stack([ex+u*ew*.92,ey-eh*arch*.75+down_*eh*arch*1.45+t*u*.5*down_+(.6 if down_>.9 else 0)],1); m=fill(np.vstack([up,edge[::-1]])) if down_<.9 else fill(np.vstack([up,lo[::-1]]))
            yy,xx=int(round(ey+eh+3)),int(round(ex)); near=rgb[yy-1:yy+2,xx-2:xx+3].reshape(-1,3); c=np.median(near,0); c=c if np.abs(c-skin).max()<45 else skin
            g=on(g,m,c*.955); l=line(edge,1.35); g=on(g,l,dark*.7); cov=np.maximum(cov,np.maximum(cv2.dilate(m[...,0],np.ones((3,3),np.uint8)) if down_>.9 else m[...,0],l[...,0]))
        out[k]=(g,cv2.GaussianBlur(cov,(0,0),.45))
    R={}
    for k,(g,m) in out.items():
        m=m*cv2.GaussianBlur(solid.astype(np.float32),(0,0),.6)*(al[...,0]>250); ys,xs=np.nonzero(m>.01); a,b,c,d=xs.min()-1,ys.min()-1,xs.max()+2,ys.max()+2
        R[k]=(int(a),int(b),np.dstack([g[b:d,a:c].clip(0,255),np.full((d-b,c-a,1),255.),m[b:d,a:c,None]*255]).round().astype(np.uint8))
    return R
def main():
    N={}
    for p,s in FACE:
        for suit in (0,1):
            for k,v in run(p,s,suit).items(): N[p+'suit'*suit,s,k]=v
    pickle.dump(N,open('/home/claude/work/drawn/'+('suitpatches.pkl'),'wb')); print(len(N))
if __name__=='__main__': main()
