"""python3 suitface.py [low brink maggie]   where the face of the standing one lies in every drawing of the one in the helmet -> av1/<p>suit_<sight>.idle.face.npz (F, good); a sheet with an open mouth and shut eyes in /tmp/sf.jpg"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,pickle
from mouths import pre,gray,face,FW,FH
from scipy.ndimage import gaussian_filter1d as gf
CR=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,150,1e-6)
def ecc(a,b,M,m,mode=cv2.MOTION_AFFINE):
    try: return cv2.findTransformECC(a,b,M.astype(np.float32).copy(),mode,CR,m,3)
    except cv2.error: return 0.,M
def three(M): return np.vstack([M,[0,0,1]])
# eyes, mouth and chin: on the face of the standing one, and in the helmet (from 80 beside the middle and the top of the drawing)
MARKS={('low','front'):(((50.6,55.3),(80.6,56.2),(64.7,80),(64,99.4)),((66.2,72.3),(96.2,72),(81.5,100.8),(81.5,115.4))),('low','slant'):(((44.7,55.3),(70.6,55.3),(59.4,78.1),(51.6,95.3)),((53.5,70.8),(77.7,70.8),(62.3,96.2),(55.8,112.7))),
('low','side'):(((66.3,55.6),(56.3,78.1),(51.6,93.8)),((30.8,70.8),(27.3,96.9),(21.2,113.5))),('brink','front'):(((51.6,59),(78,60.3),(65,85),(64.7,101)),((68.5,76.5),(92.3,76.2),(81.5,100),(81.5,116))),
('brink','slant'):(((46.9,52.8),(69,52.5),(56.3,75.3),(51.6,91.9)),((50.8,73),(69.2,73.5),(58.5,96.9),(55.8,113))),('brink','side'):(((64,49.7),(56.3,74.4),(51.6,91.3)),((31.5,73),(24.6,98.5),(21,112.3))),
('maggie','front'):(((48.4,58.8),(77.5,58.8),(63.1,83.1),(64,98.4)),((65.4,75.4),(95.4,75.4),(81.5,100.8),(81.5,115))),('maggie','slant'):(((50.6,60),(72.8,61.3),(60,85),(59.4,97.2)),((55.4,73),(80.4,73),(63.8,98.5),(67.3,112.3))),('maggie','side'):(((66.6,58.1),(54.7,83.1),(56.3,97.2)),((30,75.8),(20.4,100.8),(23,113.8)))}
def begin(p,s,mid,top):
    "upright: how much wider and higher, and where to"
    a,b=[np.array(v,np.float64) for v in MARKS[p,s]]; b=b+[int(mid)-80,top]; ky=np.polyfit(a[:,1],b[:,1],1); kx=np.polyfit(a[:,0],b[:,0],1) if s!='side' else (ky[0],(b[:,0]-ky[0]*a[:,0]).mean()); return np.float32([[kx[0],0,kx[1]],[0,ky[0],ky[1]]])
NEW={}
def run(p,s):
    B=np.load('out/%s_%s.npz'%(p,s)); ref=face(B['idle_D'][0],B['box'],*B['idle_J'][0,33,:2]); rg=gray(ref); x0,x1={'front':(30,98),'slant':(16,86),'side':(14,84)}[s]; m=np.zeros((FH,FW),np.uint8); m[36:116,x0:x1]=255; cut=rg[36:116,x0:x1].copy(); O=np.float32([[1,0,-x0],[0,1,-36],[0,0,1]])
    Z=np.load('out/%ssuit_%s.npz'%(p,s)); D=np.concatenate([Z['steer_D'],Z['does_D']]); g=[gray(pre(d)) for d in D]; ys,xs=np.nonzero(D[0][...,3]>128); top=ys.min(); mid=(xs.min()+xs.max())/2
    A0=begin(p,s,(xs.min()+xs.max())//2,top); cut=rg[40:112,x0+4:x1-4].copy(); O=np.float32([[1,0,-x0-4],[0,1,-40],[0,0,1]]); r=ecc(cut,g[0],(three(A0)@np.linalg.inv(O))[:2],None); A=(three(r[1])@O)[:2]
    far=np.abs((A-A0)@np.float32([[45,85,64],[50,50,95],[1,1,1]])).max(); print('   from',np.round(A0,2).tolist(),'to %.2f, %.1f away'%(r[0],far)); best=(r[0],A if r[0]>.6 and far<7 else A0)
    cc,A=best; print(p,s,'%.3f'%cc,np.round(A,3).tolist(),flush=True)
    # and from there on along the film: the face of the first drawing, to all others
    hm=cv2.warpAffine(m,A.astype(np.float32),(D.shape[2],D.shape[1])); yy,xx=np.nonzero(hm>128); hx0,hx1,hy0,hy1=xx.min()-3,xx.max()+4,yy.min()-3,yy.max()+4; g0=g[0][hy0:hy1,hx0:hx1].copy(); U=np.float32([[1,0,hx0],[0,1,hy0],[0,0,1]]); I=U[:2]; T=I.copy(); Q=[];C=[]
    for i in range(len(D)):
        c,N=ecc(g0,g[i],T,None)
        if c<.8: c,N=ecc(g0,g[i],I,None)
        T=N if c>.8 else T; Q.append((three(T)@np.linalg.inv(U))[:2]); C.append(c)
    Q=np.array(Q,np.float64); C=np.array(C); S=gf(Q,1.0,axis=0,mode='nearest'); F=[];x_=[]
    for q in S: W=three(q)@three(A); F.append(np.linalg.inv(W)[:2])
    F=[(np.vstack([m,[0,0,1]])@np.array([[1,0,-float(Z['box'][0])],[0,1,-float(Z['box'][1])],[0,0,1]]))[:2] for m in F] # from the ground point, as the game counts
    good=(C>.86).astype(int); np.savez('av1/%ssuit_%s.idle.face.npz'%(p,s),F=np.array(F),good=good,cc=cc,moved=1); print('   fits: worst %.2f, half below %.2f, good %d of %d'%(C.min(),np.median(C),good.sum(),len(C)),flush=True)
    # the same mouths and lids, in the colours of this drawing and without anything of the collar
    P=pickle.load(open('patches.pkl','rb')); R=[]; there=cv2.warpAffine(pre(D[0]),A.astype(np.float32),(FW,FH),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); skin=lambda q:(q[...,3]>250)&(q[...,0]>150)&(q[...,0]-q[...,2]>70)&(q[...,2]>60); both=skin(ref)&skin(there); both[:40]=0; gain=np.median(there[both][:,:3],0)/np.median(ref[both][:,:3],0); print('   skin x',np.round(gain,2),both.sum()); chin=MARKS[p,s][0][-1][1]
    for k in range(5):
        q=P.get((p,s,k))
        if not q or (k==2 and s=='side' and p!='maggie'): continue
        x,y,b=q; b=b.astype(np.float32).copy(); a=b[...,3:4]/255; c=b[...,:3]/np.maximum(a,.01); lum=c@np.float32((.3,.55,.15)); cloth=((c[...,2]<48)&(c[...,0]>120))|((c[...,2]>c[...,0]*1.05)&(lum>14))|((c.max(2)-c.min(2)<26)&(lum>70)&(lum<190)); yy=np.arange(b.shape[0])+y
        w=1-np.clip((yy-chin-(8 if k in (3,4) else 4))/6.,0,1)[:,None]; 
        if k!=2: low_=(yy>chin-12)[:,None]; w=w*(1-cv2.GaussianBlur((cloth&low_).astype(np.float32),(0,0),1.2)*1.6).clip(0,1)
        b[...,:3]*=gain; b*=w[...,None]; b=b.clip(0,255); b[...,:3]=np.minimum(b[...,:3],b[...,3:4]); NEW[p+'suit',s,k]=(x,y,b.round().astype(np.uint8))
    for n,k in ((0,None),(0,3),(0,2),(30,1),(30,3),(60,2),(60,4),(110,3),(150,4)):
        if k is not None and (p+'suit',s,k) not in NEW: k=None
        d=pre(D[n]); 
        if k is not None:
            q=NEW[p+'suit',s,k]; full=np.zeros((FH,FW,5),np.float32); h,w=q[2].shape[:2]; full[q[1]:q[1]+h,q[0]:q[0]+w]=q[2]; f=cv2.warpAffine(full,(np.array([[1,0,-float(Z['box'][0])],[0,1,-float(Z['box'][1])],[0,0,1]])@np.linalg.inv(three(F[n])))[:2],(d.shape[1],d.shape[0]),flags=cv2.INTER_LINEAR); a=f[...,4:]/255; d=d*(1-a)+f[...,:4]*a
        c=d[...,:3]+90*(1-d[...,3:]/255); x=int(mid)-70; R.append(cv2.putText(cv2.resize(c.clip(0,255).astype(np.uint8)[top+20:top+130,x:x+140],None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)[...,::-1].copy(),'%d/%s'%(n,k),(3,12),0,.4,(0,255,255),1))
    return np.hstack(R)
if __name__=='__main__':
    O=[run(p,s) for p in (sys.argv[1:] or ('low','brink','maggie')) for s in ('front','slant','side')]; w=max(o.shape[1] for o in O); pickle.dump(NEW,open('suitpatches.pkl','wb')); cv2.imwrite('/tmp/sf.jpg',np.vstack([np.hstack([o,np.zeros((o.shape[0],w-o.shape[1],3),np.uint8)]) for o in O]),[1,90])
