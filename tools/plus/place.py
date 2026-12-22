# picture of ours -> place for the game: python3 place.py picture.png light-id outline.txt-numbers(8) [no-front]
import cv2,numpy as np,pickle,struct,sys,os
W=448; pic,ID=sys.argv[1],int(sys.argv[2]); BOX=[tuple(map(int,p.split(','))) for p in sys.argv[3].split(' ')]; FRONT=len(sys.argv)<5
a=cv2.imread(pic)[...,::-1]; h,w=a.shape[:2]; r=W/200
if w/h>r: x=int((w-h*r)/2); a=a[:,x:x+int(h*r)]
else: y=int((h-w/r)/2); a=a[y:y+int(w/r)]
a=cv2.pyrMeanShiftFiltering(np.ascontiguousarray(a),5,10); a=cv2.resize(a,(W,200),interpolation=cv2.INTER_AREA).astype(np.float32)/255
cv2.setRNGSeed(2); _,_,c=cv2.kmeans(cv2.cvtColor(a,cv2.COLOR_RGB2LAB).reshape(-1,3),144,None,(3,30,.1),1,cv2.KMEANS_PP_CENTERS); c=(cv2.cvtColor(c[None],cv2.COLOR_LAB2RGB)[0]*255).clip(0,255); c=c[np.argsort(c.sum(1))]
from PIL import Image
p=np.vstack([c,np.repeat(c[:1],112,0)]).astype(np.uint8); P=Image.new('P',(1,1)); P.putpalette(p.tobytes()); A=Image.fromarray((a*255).astype(np.uint8)); q0=np.array(A.quantize(palette=P,dither=Image.Dither.NONE)); q=np.array(A.quantize(palette=P,dither=Image.Dither.FLOYDSTEINBERG)); br=a.max(2)>.6; q[br]=q0[br]; q=np.minimum(q,143); idx=(q+16).astype(np.uint8); img=p[q]
m=np.zeros((200,W),np.uint8)
if FRONT:
    g=cv2.GaussianBlur(img.max(2),(0,0),1.2); m=((g<34)&(np.mgrid[0:200,0:W][0]>95)).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,l,st,_=cv2.connectedComponentsWithStats(m); m=np.isin(l,[i for i in range(1,n) if st[i,1]+st[i,3]>=198 and st[i,4]>300]).astype(np.uint8)
D='/home/claude/work/depth'; sys.path.insert(0,D); d=open(D+'/rooms.bin','rb').read(); i=0
while i+40<=len(d):
    hd=struct.unpack('<10i',d[i:i+40]); i+=40
    if hd[1]==105: act=np.frombuffer(d[i:i+768],np.uint8).reshape(256,3).copy()
    i+=768+400*hd[5]+hd[7]*44
pal=act.copy(); pal[16:160]=p[:144]
open('/home/claude/work/nowa/place%d.bin'%ID,'wb').write(struct.pack('<hh8h',W,200,*sum(BOX,()))+pal.tobytes()+idx.tobytes()+m.tobytes())
os.chdir(D); import da,final,builtins
R={ID:dict(w=W,h=200,img=img,z=m,got=np.ones(W,bool),top=0,boxes=np.array([[0]*8+[0,0,255],sum(BOX,())+(0,0,255)]))}
final.load=lambda:R; pickle.dump({ID:np.asarray(da.one(img),np.float32)},open('/tmp/da1.pkl','wb')); op=open; builtins.open=lambda f,*x,**y:op('/tmp/da1.pkl' if f=='da.pkl' else f,*x,**y); O=final.build(); builtins.open=op
F=pickle.load(open('final.pkl','rb')); F[ID]=O[ID]; pickle.dump(F,open('final.pkl','wb')); print('ok',ID,'front',round(float(m.mean()),3))
