# icons.dat: the pictures of things, topics and medals. python3 pack.py out
import cv2,sys,struct,zlib,numpy as np; from PIL import Image
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); os.chdir(os.path.dirname(os.path.abspath(__file__)))
W,H=240,224; out=[]
S={'a':(4,3,(619,620,621,628,629,630,631,632,637,643,651,635)),'b':(4,3,(633,634,636,652,678,892,691,657,658,659,660,648)),'c':(4,3,(639,640,641,642,647,649,662,663,664,680,666,672)),'d':(4,3,(667,864,851,668,682,683,684,685,686,694,695,665))}
def fit(c,w,h,part):
    a=np.array(c); n,l,st,_=cv2.connectedComponentsWithStats((a[...,3]>24).astype(np.uint8),connectivity=8); big=st[1:,4].max(); keep=np.isin(l,[k for k in range(1,n) if st[k,4]>big*.07]); a[~cv2.dilate(keep.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)]=0; c=Image.fromarray(a); a=a[...,3]; ys,xs=np.where(a>24); c=c.crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1)); k=min(w*part/c.width,h*part/c.height)
    p=np.array(c).astype(np.float32); p[...,:3]*=p[...,3:]/255; c=Image.merge('RGBA',[Image.fromarray(p[...,i]).resize((round(c.width*k),round(c.height*k)),Image.LANCZOS).point(lambda v:v).convert('L') for i in range(4)])
    o=Image.new('RGBA',(w,h),(0,0,0,0)); o.paste(c,((w-c.width)//2,(h-c.height)//2)); return o
def add(i,im): 
    a=np.array(im); a[...,:3]=np.minimum(a[...,:3],a[...,3:]); d=a.astype(np.int16); d[:,1:]-=a[:,:-1]; out.append((i,im.width,im.height,zlib.compress((d&255).astype(np.uint8).transpose(2,0,1).tobytes(),9),im))
for f,(cx,cy,ids) in S.items():
    im=Image.open(f+'.png').convert('RGBA'); w,h=im.width/cx,im.height/cy
    for n,i in enumerate(ids): x,y=n%cx,n//cx; add(i,fit(im.crop((int(x*w),int(y*h),int((x+1)*w),int((y+1)*h))),W,H,.94))
im=Image.open('e.png').convert('RGB'); g=np.array(im).max(2)>16; X=np.where(g.mean(0)>.3)[0]; Y=np.where(g.mean(1)>.3)[0]
def runs(v): s=np.split(v,np.where(np.diff(v)>8)[0]+1); return [(int(r[0]),int(r[-1])+1) for r in s if len(r)>200]
rx,ry=runs(X),runs(Y); print(rx,ry)
for n,i in enumerate((670,671,673,675,676,677,687)):
    x0,x1=rx[n%4]; y0,y1=ry[n//4]; x0+=6; x1-=6; h=(x1-x0)*H/W; m=(y0+y1)/2+(-10 if n==1 else 0); t=im.crop((x0,int(m-h/2),x1,int(m+h/2))).resize((W-12,H-12),Image.LANCZOS); o=Image.new('RGBA',(W,H),(12,10,14,255)); o.paste(t,(6,6)); add(i,o)
if os.path.exists('m1.png'):
    for k,f in enumerate(('m1.png','m2.png')):
        im=Image.open(f).convert('RGBA'); w=im.width/4
        for n in range(16): x,y=n%4,n//4; add(1000+k*16+n,fit(im.crop((int(x*w),int(y*w),int((x+1)*w),int((y+1)*w))),200,200,.98))
im=Image.open('cursor.png').convert('RGBA'); w=im.width//4 # the parts of the cursor, 1100 and up, on the middle they turn around
for n in range(16):
    c=np.array(im.crop((n%4*w,n//4*w,n%4*w+w,n//4*w+w))).astype(np.float32); c[...,:3]*=c[...,3:]/255; a=c[...,3]
    ys,xs=np.where(a>(150 if n not in(11,12,13,14) else 60)); cx,cy=(xs.min()+xs.max()+1)/2,(ys.min()+ys.max()+1)/2
    k=1.
    if n==3: cx,cy=xs.min(),ys[xs.argmin()]; k=.78 # its point
    if n in(11,12): _,_,_,(cx,cy)=cv2.minMaxLoc(cv2.GaussianBlur(np.pad(c[60:-60,60:-60].sum(2),60),(0,0),9))
    M=np.float32([[k,0,w/2-cx*k],[0,k,w/2-cy*k]]); c=cv2.warpAffine(c,M,(w,w),flags=cv2.INTER_LINEAR)
    yy,xx=np.mgrid[:w,:w]; r=np.maximum(abs(xx-w/2+.5),abs(yy-w/2+.5))/(w/2); c*=np.clip((1-r)/.08,0,1)[...,None]
    if n in(11,12): q=np.clip(1-np.hypot(xx-w/2,yy-w/2)/(w*.42),0,1); c*=(q*q*(3-2*q))[...,None]
    add(1100+n,Image.fromarray(np.clip(cv2.resize(c,(208,208),interpolation=cv2.INTER_AREA)+.5,0,255).astype(np.uint8),'RGBA'))
b=np.array(Image.open('button.jpg').convert('RGB')).astype(np.float32) # the inventory button, painted on green
g=b[...,1]-np.maximum(b[...,0],b[...,2]); al=np.clip(1-(g-14)/150,0,1); b[...,1]=np.minimum(b[...,1],np.maximum(b[...,0],b[...,2])+2); ys,xs=np.where(al>.5); b=np.dstack([b*al[...,None],al*255])[ys.min():ys.max()+1,xs.min():xs.max()+1]
add(1300,Image.fromarray(np.clip(cv2.resize(b,(232,280),interpolation=cv2.INTER_AREA)+.5,0,255).astype(np.uint8),'RGBA'))
import pickle # the handheld computer of the HD style, ../tablet/make.py
for k,a in pickle.load(open('../tablet/tablet.pkl','rb')).items(): add(k,Image.fromarray(a,'RGBA'))
import hourglass # 1350 its frame, 1351 and up the sand; what is transparent is multiplied already
for n_,v in enumerate(hourglass.pictures()): add(1350+n_,Image.fromarray(v,'RGBA'))
def tile(fn): # what is finer than a few pixels, so that it repeats without a seam
    g=cv2.imread(fn,0).astype(np.float32)[4:-4,4:-4]; g-=cv2.GaussianBlur(g,(0,0),22); n=600; k=88; g=g[40:40+n,300:300+n]; w=np.linspace(0,1,k)
    c=(w/np.sqrt(w*w+(1-w)**2)).astype(np.float32); d=((1-w)/np.sqrt(w*w+(1-w)**2)).astype(np.float32); m=n-k; a=g[:,:m].copy(); a[:,:k]=a[:,:k]*c+g[:,m:]*d; b=a[:m].copy(); b[:k]=b[:k]*c[:,None]+a[m:]*d[:,None]; assert b.shape==(512,512); return np.clip(128+b/b.std()*26,0,255)
r,m=tile('grain_rock.png'),tile('grain_metal.png'); v=np.dstack([r,m,r*0,r*0+255]).astype(np.uint8)
d=v.astype(np.int16); d[:,1:]-=v[:,:-1]; out.insert(0,(1200,512,512,zlib.compress((d&255).astype(np.uint8).transpose(2,0,1).tobytes(),9),Image.fromarray(v,'RGBA'))); print('grain',len(out[0][3])//1024,'KB')
sys.path.insert(0,'../paint'); import make as paint_; v=paint_.picture(); os.chdir(os.path.dirname(os.path.abspath(__file__))) # the painted surfaces: not a picture with an edge, so nothing is multiplied by the last channel
d=v.astype(np.int16); d[:,1:]-=v[:,:-1]; out.insert(1,(1201,v.shape[1],v.shape[0],zlib.compress((d&255).astype(np.uint8).transpose(2,0,1).tobytes(),9),Image.fromarray(v,'RGBA'))); print('surfaces',len(out[1][3])//1024,'KB')
import importlib.util as iu_; q_=iu_.spec_from_file_location('panels','../frames/make.py'); m_=iu_.module_from_spec(q_); q_.loader.exec_module(m_)
for i_,v in m_.pictures().items(): # beside the movies; what is transparent is multiplied already
    d=v.astype(np.int16); d[:,1:]-=v[:,:-1]; out.insert(2,(i_,v.shape[1],v.shape[0],zlib.compress((d&255).astype(np.uint8).transpose(2,0,1).tobytes(),9),Image.fromarray(v,'RGBA')))
with open(sys.argv[1],'wb') as f:
    f.write(b'DICO'+struct.pack('<i',len(out)))
    for i,w,h,d,_ in out: f.write(struct.pack('<4i',i,w,h,len(d))+d)
out=out[-16:]; C=8; s=Image.new('RGB',(C*124,((len(out)+C-1)//C)*116),(70,72,90))
for n,(i,w,h,d,im) in enumerate(out): t=im.resize((120,112)); q=np.array(t); b=Image.new('RGBA',t.size,(70,72,90,255)); z=np.array(b).astype(int); z[...,:3]=q[...,:3]+z[...,:3]*(255-q[...,3:])//255; s.paste(Image.fromarray(z.astype(np.uint8)).convert('RGB'),(n%C*124+2,n//C*116+2))
s.save('/tmp/kk.png'); print(len(out),os.path.getsize(sys.argv[1])//1024,'KB')
