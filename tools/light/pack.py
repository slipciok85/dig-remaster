import pickle,cv2,numpy as np,struct,zlib,sys
from lights import L,SUN,W
from life import life
from near import near
from rooms import load
from holes import holes
R_=load()
O=pickle.load(open('final.pkl','rb')); KIND={'s':0,'p':1,'f':2,'w':3}; out=b''; n=0
for k,o in sorted(O.items()):
    G,w=o['G'],o['w']; img=o['img'].astype(np.float32)/255; H=G-np.mgrid[0:200,0:w][0]
    fy=np.where(o['floor'])[0]; top=float(np.percentile(fy,4)) if len(fy) else 110.
    ls=[]
    for l in L.get(k,[]):
        x,y,kind,reach,st=l[:5]; x0,x1,y0,y1=max(0,x-13),min(w,x+14),max(0,y-11),min(200,y+12); p=img[y0:y1,x0:x1].reshape(-1,3); m=p.max(1)
        c=p[m>=np.percentile(m,65)].mean(0); lum=float(c.max()); c=c/max(lum,1e-3); c=np.clip(c.mean()+(c-c.mean())*1.25,0,1)
        g=float(G[y,x]); h=g-y
        if kind=='s': h=max(h,95.); g=max(g,top-14)
        else: h=max(h,16.); g+=5
        ls.append(struct.pack('<ffffffffff',x,y,h,g,reach,st,*c,lum)+struct.pack('<i',KIND[kind]))
    sun=SUN.get(k)
    if not sun and not ls:              # from the brighter side, gently
        a=img.mean(2); s=float((a[:,w//2:].mean()-a[:,:w//2].mean())/(a.mean()+.05)); sun=(float(np.clip(s*1.2,-.8,.8)),.9,.4,.35)
    sun=sun or (0,0,0,0)
    g16=np.round(np.clip(G,0,400)*16).astype(np.int32); dx=np.diff(g16,axis=1,prepend=0); dd=np.diff(dx,axis=0,prepend=0).astype(np.int16).astype('<u2')
    b=dd.tobytes(); a8=np.frombuffer(b,np.uint8)
    far=np.round(cv2.GaussianBlur(o['far'],(0,0),.6)*63).astype(np.uint8); f8=np.diff(far.astype(np.int16),axis=1,prepend=0).astype(np.uint8)
    wat=o['water'].astype(np.uint8)*(2 if k==61 else 1)+o['floor'].astype(np.uint8)*4+(holes(k,R_[k],G)*8 if k in R_ else 0)+near(k,w,o['img'])*16
    z=zlib.compress(a8[0::2].tobytes()+a8[1::2].tobytes()+f8.tobytes()+wat.tobytes()+life(k,o['img'],w).tobytes(),9)
    out+=struct.pack('<iiii4fi',k,w,len(ls),len(z),*sun,0)+b''.join(ls)+z; n+=1
open(sys.argv[1],'wb').write(b'DRL2'+struct.pack('<i',n)+out); print(n,'rooms',len(out)//1024,'KB')
