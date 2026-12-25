"land.png + isl.png -> menuhd.dat: painting, what lies behind the ledge, masks, rocks"
import cv2,numpy as np,struct,zlib
L=cv2.imread('land.png'); H,W=L.shape[:2]; hsv=cv2.cvtColor(L,cv2.COLOR_BGR2HSV); lab=cv2.cvtColor(L,cv2.COLOR_BGR2LAB).astype(int); yy,xx=np.mgrid[0:H,0:W]
# the ledge and the cliff in front
P=np.array([[1165,1152],[1168,1050],[1200,1000],[1182,960],[1183,850],[1205,838],[1240,815],[1300,808],[1350,800],[1430,790],[1445,766],[1530,757],[1730,752],[1735,740],[1815,733],[1820,690],[1845,640],[1880,560],[1900,470],[1915,400],[1935,340],[1965,290],[1975,200],[1980,150],[2003,120],[2004,72],[2048,58],[2048,1152]])
g=np.full((H,W),cv2.GC_BGD,np.uint8); poly=np.zeros((H,W),np.uint8); cv2.fillPoly(poly,[P],1)
g[cv2.dilate(poly,np.ones((45,45)))>0]=cv2.GC_PR_BGD; g[poly>0]=cv2.GC_PR_FGD; g[cv2.erode(cv2.copyMakeBorder(poly,60,60,60,60,cv2.BORDER_REPLICATE),np.ones((61,61)))[60:-60,60:-60]>0]=cv2.GC_FGD
cv2.grabCut(L,g,None,np.zeros((1,65)),np.zeros((1,65)),6,cv2.GC_INIT_WITH_MASK); f=((g==1)|(g==3)).astype(np.uint8)
n,l,s,_=cv2.connectedComponentsWithStats(f); f=(l==1+s[1:,4].argmax()).astype(np.uint8); n,l,s,_=cv2.connectedComponentsWithStats(1-f); f[(l>0)&(s[l,4]<20000)]=1; f=cv2.morphologyEx(f,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
fg=cv2.GaussianBlur(f.astype(np.float32),(0,0),.9)
# sky: everything above the land
Q=np.array([[0,477],[50,474],[150,474],[285,480],[293,497],[308,512],[391,513],[393,477],[458,476],[466,514],[488,516],[495,479],[506,479],[514,545],[560,512],[725,503],[735,500],[800,500],[815,504],[860,506],[862,473],[871,470],[873,437],[888,437],[893,470],[895,512],[930,509],[938,498],[974,498],[988,512],[1016,511],[1020,507],[1032,507],[1036,513],[1048,511],[1058,495],[1090,494],[1100,513],[1295,515],[1300,508],[1318,507],[1344,507],[1360,510],[1376,517],[1500,515],[1508,512],[1519,512],[1524,516],[1617,514],[1622,470],[1631,465],[1643,472],[1648,500],[1652,514],[1900,513],[1900,1152],[0,1152]])
land=np.zeros((H,W),np.uint8); cv2.fillPoly(land,[Q],1); g=np.where(land>0,cv2.GC_PR_BGD,cv2.GC_PR_FGD).astype(np.uint8); g[cv2.erode(land,np.ones((15,9),np.uint8),borderValue=1)>0]=cv2.GC_BGD; g[cv2.dilate(land,np.ones((15,9),np.uint8))==0]=cv2.GC_FGD; g[f>0]=cv2.GC_BGD
k=np.zeros((H,W),np.uint8)
for x0 in range(0,W,256): # colours change a lot from left to right
    a0,a1=max(0,x0-60),min(W,x0+316); G=g[380:640,a0:a1].copy()
    cv2.grabCut(cv2.GaussianBlur(L[380:640,a0:a1],(0,0),.8),G,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK); k[380:640,x0:x0+256]=(((G==1)|(G==3)).astype(np.uint8))[:,x0-a0:x0-a0+256]
k[:380]=1; k[f>0]=0; k=cv2.morphologyEx(k,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,l,s,_=cv2.connectedComponentsWithStats(1-k); k[(l>0)&(s[l,4]<400)]=1
sky=cv2.GaussianBlur(k.astype(np.float32),(0,0),1.0)
h_,s_,v_=[hsv[...,i].astype(int) for i in range(3)]
riv=((h_<24)&(s_>150)&(v_>205)&(yy>525)&(f==0)&(xx>1000)&(xx<1620)).astype(np.uint8); riv=cv2.morphologyEx(riv,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); river=cv2.GaussianBlur(riv.astype(np.float32),(0,0),1.5)
cr=((h_>45)&(h_<80)&(v_>120)&(s_>70)&(xx>1820)).astype(np.float32); cryst=cv2.GaussianBlur(cr,(0,0),1.2)
cv2.imwrite('m.jpg',cv2.resize(np.dstack([river,sky,fg])*255,(1024,576)).astype(np.uint8))
# behind the ledge
band=(cv2.dilate(f,np.ones((9,9),np.uint8))>0)
small=cv2.inpaint(cv2.resize(L,(W//2,H//2),interpolation=cv2.INTER_AREA),cv2.resize(band.astype(np.uint8),(W//2,H//2),interpolation=cv2.INTER_NEAREST),5,cv2.INPAINT_TELEA)
fill=cv2.resize(small,(W,H),interpolation=cv2.INTER_CUBIC); B=np.where(band[...,None],fill,L)
deep=cv2.erode(cv2.copyMakeBorder(f,50,50,50,50,cv2.BORDER_REPLICATE),np.ones((81,81),np.uint8))[50:-50,50:-50]>0; B[deep]=(30,14,20)
# rocks: atlas of 1024 x 512
I=cv2.imread('isl.png').astype(np.float32); green=I[...,1]-np.maximum(I[...,0],I[...,2]); a=1-np.clip((green-20)/120,0,1); I[...,1]=np.minimum(I[...,1],np.maximum(I[...,0],I[...,2])); n,l,s,_=cv2.connectedComponentsWithStats((a>.5).astype(np.uint8)); C=[i for i in range(1,n) if s[i,4]>1500]; C.sort(key=lambda i:-s[i,4]); print([tuple(s[i]) for i in C])
A=np.zeros((640,1024,4),np.float32); rects=[]; x=y=6; rowh=0
for i in C:
    X,Y,w,h=s[i,:4]; q=0.42 if len(rects)==0 else .48; c=np.dstack([I,a*255])[Y-6:Y+h+6,X-6:X+w+6].copy(); own=cv2.dilate((l==i).astype(np.uint8),np.ones((9,9)))[Y-6:Y+h+6,X-6:X+w+6]; c[...,3]*=own; c[...,:3]*=c[...,3:]/255
    c=cv2.resize(c,None,fx=q,fy=q,interpolation=cv2.INTER_AREA); hh,ww=c.shape[:2]
    if x+ww>1018: x=6; y+=rowh+8; rowh=0
    A[y:y+hh,x:x+ww]=c; rects.append((x,y,ww,hh)); x+=ww+8; rowh=max(rowh,hh)
print(rects,y+rowh); cv2.imwrite('atlas.png',A)
# a small codec of our own: 8x8 cosine blocks, brightness and half as fine colour, packed by zlib
ZZ=sorted(range(64),key=lambda k:(k//8+k%8,(k//8 if (k//8+k%8)%2 else k%8)))
def plane(p,q0):
    h,w=p.shape; H8,W8=(h+7)//8*8,(w+7)//8*8; p=np.pad(p,((0,H8-h),(0,W8-w)),'edge').astype(np.float32)-128
    i=np.arange(8); D=np.cos((2*i[None]+1)*i[:,None]*np.pi/16)*np.sqrt(.25); D[0]/=np.sqrt(2)
    b=p.reshape(H8//8,8,W8//8,8).transpose(0,2,1,3); c=D@b@D.T
    u,v=np.mgrid[0:8,0:8]; Q=q0*(1+.42*(u+v)); Q[0,0]=q0
    z=np.sign(c)*np.floor(np.abs(c)/Q+.36); z=z.astype(int); z=z.reshape(z.shape[0],z.shape[1],64)
    dc=z[...,0].copy(); dc[:,1:]-=z[:,:-1,0]; dc[1:,0]-=z[:-1,0,0]; z[...,0]=dc; z=np.clip(z,-1000,1000)
    out=[]
    for k in ZZ: out.append(z[...,k].ravel())
    z=np.concatenate(out); lo=(z&255).astype(np.uint8); e=((z>>8)&255).astype(np.uint8); return lo.tobytes()+e.tobytes()
def enc(bgr,q):
    y=cv2.cvtColor(bgr.clip(0,255).astype(np.uint8),cv2.COLOR_BGR2YCrCb).astype(np.float32); c=cv2.resize(y[...,1:],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    raw=plane(y[...,0],q)+plane(c[...,0],q*1.5)+plane(c[...,1],q*1.5); z=zlib.compress(raw,9); return struct.pack('<iifi',bgr.shape[1],bgr.shape[0],q,len(z))+z
def gray(m):
    m=(np.clip(m,0,1)*255+.5).astype(np.uint8); d=m.copy(); d[:,1:]-=m[:,:-1]; z=zlib.compress(d.tobytes(),9); return struct.pack('<iii',m.shape[1],m.shape[0],len(z))+z
S=cv2.bilateralFilter(L,5,7,2); parts=[enc(S,3),enc(cv2.resize(B,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),6),gray(fg),gray(sky),gray(river),gray(cv2.resize(cryst,None,fx=.5,fy=.5)),enc(A[...,:3],4),gray(A[...,3]/255)]
print([len(p) for p in parts],sum(map(len,parts))); open('menuhd.dat','wb').write(b'DRMH'+struct.pack('<i',len(rects))+b''.join(struct.pack('<4i',*r) for r in rects)+b''.join(parts)); cv2.imwrite('b.jpg',cv2.resize(B,(1024,576)))
