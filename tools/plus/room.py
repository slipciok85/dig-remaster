# the chamber: picture -> 448x200, colours 16-159 of a palette of the game, mask of what stands in front, light data
import cv2,numpy as np,pickle,struct,sys,importlib
W=448; BOX=[(62,167),(396,167),(396,181),(62,181)]
a=cv2.imread('room.png')[...,::-1].copy(); s=1.25; a=a[int(47*s):int(495*s),int(10*s):int(1013.5*s)]; a=cv2.pyrMeanShiftFiltering(a.copy(),5,12)
a=cv2.resize(a,(W,200),interpolation=cv2.INTER_AREA).astype(np.float32)/255; h=cv2.cvtColor(a,cv2.COLOR_RGB2HSV); h[...,1]=np.clip(h[...,1]*1.10+.02,0,1); h[...,2]=np.clip(h[...,2]*1.12,0,1); a=cv2.cvtColor(h,cv2.COLOR_HSV2RGB)
cv2.setRNGSeed(2); _,_,c=cv2.kmeans(cv2.cvtColor(a,cv2.COLOR_RGB2LAB).reshape(-1,3),144,None,(3,30,.1),1,cv2.KMEANS_PP_CENTERS); c=(cv2.cvtColor(c[None],cv2.COLOR_LAB2RGB)[0]*255).clip(0,255); c=c[np.argsort(c.sum(1))]
from PIL import Image
p=np.vstack([c,np.repeat(c[:1],112,0)]).astype(np.uint8); P=Image.new('P',(1,1)); P.putpalette(p.tobytes()); A=Image.fromarray((a*255).astype(np.uint8)); q0=np.array(A.quantize(palette=P,dither=Image.Dither.NONE)); q=np.array(A.quantize(palette=P,dither=Image.Dither.FLOYDSTEINBERG)); br=a.max(2)>.6; q[br]=q0[br]; q=np.minimum(q,143); idx=(q+16).astype(np.uint8); img=p[q]
# rocks in front
g=cv2.GaussianBlur(img.max(2),(0,0),1.2); m=((g<34)&(np.mgrid[0:200,0:W][0]>95)).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,l,st,_=cv2.connectedComponentsWithStats(m); k=[i for i in range(1,n) if st[i,1]+st[i,3]>=198 and st[i,4]>300]; m=np.isin(l,k)
# actors keep the colours they have on the cliff
sys.path.insert(0,'/home/claude/work/depth'); d=open('/home/claude/work/depth/rooms.bin','rb').read(); i=0
while i+40<=len(d):
    hd=struct.unpack('<10i',d[i:i+40]); i+=40
    if hd[1]==105: act=np.frombuffer(d[i:i+768],np.uint8).reshape(256,3).copy()
    i+=768+400*hd[5]+hd[7]*44
pal=act.copy(); pal[16:160]=p[:144]
open('room.bin','wb').write(struct.pack('<hh8h',W,200,*sum(BOX,()))+pal.tobytes()+idx.tobytes()+m.astype(np.uint8).tobytes()); print('mask',m.mean())
if __name__=='__main__':
    import os; os.chdir('/home/claude/work/depth'); import da; import geo,final
    R={120:dict(w=W,h=200,img=img,z=m.astype(np.uint8),got=np.ones(W,bool),top=0,boxes=np.array([[0]*8+[0,0,255],sum(BOX,())+(0,0,255)]))}
    final.load=lambda:R; D={120:np.asarray(da.one(img[:,:448]),np.float32)}; pickle.dump(D,open('/tmp/da120.pkl','wb')); op=open
    import builtins; builtins.open=lambda f,*x,**y:op('/tmp/da120.pkl' if f=='da.pkl' else f,*x,**y); O=final.build(); builtins.open=op
    F=pickle.load(open('final.pkl','rb')); F[120]=O[120]; pickle.dump(F,open('final.pkl','wb')); print('G ok',O[120]['G'].shape)
    os.chdir('/home/claude/work/nowa'); L=cv2.imread('/tmp/low.png')[...,::-1]; L=cv2.resize(L,(L.shape[1]//8,L.shape[0]//8),interpolation=0); M=(L<250).any(2); t=img.copy()
    for x,y in((95,176),(230,174),(385,172)): hh,ww=M.shape; r=t[y-hh:y,x:x+ww]; r[M]=L[M]; f=m[y-hh:y,x:x+ww]; r[f]=img[y-hh:y,x:x+ww][f]
    cv2.polylines(t,[np.array(BOX)],True,(0,255,0),1); cv2.imwrite('/tmp/rm.png',cv2.resize(np.vstack([t,np.where(m[...,None],[255,0,0],img).astype(np.uint8)])[...,::-1],None,fx=3,fy=3,interpolation=0))
