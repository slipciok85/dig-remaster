import pickle,cv2,numpy as np
from rooms import load
from geo import geometry
from lights import L,SUN,W,NOT,EXACT
def nconv(v,m,s):
    k=lambda a:cv2.GaussianBlur(a,(0,0),s); w=k(m); return k(v*m)/np.maximum(w,1e-5),w
def toHorizon(img,water): # as far as the horizon, not only as far as there is glitter
    i=img.astype(int); yy,xx=np.mgrid[0:200,0:img.shape[1]]; sea=(i[...,0]>190)&(i[...,0]-i[...,2]>70)&(i[...,1]<128)&(yy>=56)&(yy<116)&(xx>172)&(xx<286)
    m=cv2.morphologyEx(((water>0)|sea).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); n,l=cv2.connectedComponents(m); return (l==l[90,215]).astype(np.uint8)
def build():
    R=load(); D=pickle.load(open('da.pkl','rb')); O={}
    for k,r in sorted(R.items()):
        G,far,m,i=geometry(k,r,D[k]); yy=np.mgrid[0:r['img'].shape[0],0:r['w']][0].astype(np.float32)
        fl=(m&(r['z']==0)).astype(np.float32)
        if fl.sum()<100: fl=m.astype(np.float32)
        if fl.any():                       # what can be walked on is floor: height zero there, and fading into the surroundings
            for s in (30,10,4):
                e,w=nconv(np.clip(G-yy,-60,90),fl,s); G=G-e*np.clip(w*(3 if s==30 else 2.2),0,1)
            c=cv2.GaussianBlur(fl,(0,0),1.5); G=G*(1-c)+np.minimum(G,yy+1)*c
        G=np.maximum(G,yy)
        # height in this room above which nothing stands on the floor any more: sky
        sky=np.zeros_like(yy); f=far-far.min(); 
        if k in W:
            g=np.full(yy.shape,cv2.GC_BGD,np.uint8); p=np.zeros(yy.shape,np.uint8); cv2.fillPoly(p,[np.array(W[k])],1)
            inner=cv2.erode(p,np.ones((13,13),np.uint8),borderValue=1)
            g[p>0]=cv2.GC_PR_FGD; g[(inner>0)&(p>0)]=cv2.GC_PR_FGD
            im=r['img'][...,::-1].copy(); im=cv2.GaussianBlur(im,(0,0),1.0)
            cv2.grabCut(im,g,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK); w=((g==1)|(g==3)).astype(np.uint8)
            w=cv2.morphologyEx(w,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); w=cv2.morphologyEx(w,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
            w=w*(r['z']==0) if k not in (61,) else w; w=w&(1-(m&~cv2.erode(p,np.ones((3,3))).astype(bool)).astype(np.uint8)); water=w
        elif False: pass
        else: water=np.zeros(yy.shape,np.uint8)
        for q in NOT.get(k,[]): cv2.fillPoly(water,[np.array(q)],0)
        if k in EXACT: water=np.zeros(yy.shape,np.uint8); cv2.fillPoly(water,[np.array(EXACT[k])],1)
        if k==31: water=toHorizon(r['img'],water)
        O[k]=dict(G=G,far=far,floor=m,water=water,img=r['img'],w=r['w'])
    return O
if __name__=='__main__':
    O=build(); O.update({k:v for k,v in pickle.load(open('final.pkl','rb')).items() if k not in O}); pickle.dump(O,open('final.pkl','wb')) # places of our own stay
    rows=[]
    for k in sorted(set(W)):
        im=O[k]['img'].copy(); c=cv2.findContours(O[k]['water'].copy(),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]; cv2.drawContours(im,c,-1,(0,255,0),1); cv2.putText(im,str(k),(4,14),0,.5,(255,255,0),1); rows.append(im[:200, :424])
    W0=1700; out=[]; line=np.zeros((200,W0,3),np.uint8); x=0
    for im in rows:
        if x+im.shape[1]>W0: out.append(line); line=np.zeros((200,W0,3),np.uint8); x=0
        line[:,x:x+im.shape[1]]=im; x+=im.shape[1]+4
    out.append(line); cv2.imwrite('/tmp/water.png',np.vstack(out)[...,::-1])
