"""what stands before the people in the scenes in which they are hidden.   python3 ridge.py -> match/seen.pkl {painting: {column: down to where he is seen there}}, from all pictures of these scenes (/tmp/rm_all, the T command of the test driver).
A single picture only says where he ends in it, all of them together say where the rock is: nothing of him is ever seen below it. RIDGE is that line, followed further on both sides along the rock as it is painted. In pixels of the game from where the figure stands."""
import sys,struct,pickle,collections; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
from acts import load,art
from acttakes import D_
ROCKS=[(60,119),(93,118),(96,118),(100,114),(104,110),(108,107),(112,104),(116,103),(121,103),(125,107),(127,104),(131,98),(135,95),(139,92),(145,92),(148,93),(152,90),(156,88),(163,88),(165,92),(170,89),(174,88.5),(177,100),(190,104)]
RIDGE={34:[(60,28),(84,28),(88,26),(110,26)],104:ROCKS,105:ROCKS,107:ROCKS,114:ROCKS,
 126:[(82,77),(89,72.7),(102,74.7),(111,71.3),(126,71.3),(135,70.3),(151,70.4),(164,71),(172,73),(200,73)],
 158:[(18,21),(20,18),(22,14),(26,11),(30,8),(33,5),(39,5),(41,4),(43,2),(46,-1),(50,-4),(53,-10),(58,-16),(64,-22),(70,-26)],
 171:[(130,120),(144.8,116.5),(147.5,108),(151.5,107),(152.4,120),(154,131),(156.5,139),(158.5,147.4),(160,154.3),(161.3,161),(162.6,166.4),(167.5,170.8),(173,176),(176.4,181.8),(178.5,188.7)],
 172:[(190,57),(193,50),(197,40),(200,34),(204,26),(209.3,25.3),(217,24.3),(221.4,23.2),(227,21.5),(232,23),(237,24.3),(243,26.4),(250.7,29.3),(258.6,32.5),(265.7,36.4),(272,40),(278,42),(283,45),(288,48),(292,50),(310,62)],
 203:[(120,75),(163,75),(171.5,76),(175.5,78.5),(176.5,85),(178.5,92),(184,104)],
 230:[(-200,-300),(-106,-300),(-105.4,-10),(-105,-3),(-103,0),(-101,4),(-99,7),(-97,10),(-95,11),(-40,11)],
 231:[(-35,-22),(-30.6,-24),(-23,-27.5),(45,-27.5)],
 232:[(-110,48.5),(-78.5,48.5),(-74,44.5),(-70,39.8),(-68,38.2),(-60,34),(-50,29.5),(-47,28.5),(0,28.5)]}
# in the water he ends in a level line that is another one in each picture
LEVEL={**{a:13.5 for a in (364,365,366,381,382,383)},384:1.5,385:1.5,386:1.5,387:2.5,388:2.5,389:2.5,390:2.5,391:3.5,392:3.5,393:3.5,394:3.5}
# where the drawing does not lie as he does in the game: how far it is moved, right and down
LIES=(90,92,93,113,*range(445,453)) # Low behind the edge in the cave
MOVED={a:(0,12.5) for a in LIES}
MOVED.update({575:(-18,-3),560:(-3,0),561:(5,0),578:(2,0),564:(-2,0),579:(2,0),583:(6,0),584:(-11,0),585:(-11,0),586:(-10,0),587:(-10,0),588:(-15,0),589:(-2,0),590:(6,0),591:(2,0)}) # he leans on the shovel, and does not hop to and fro
ENDS={a:151. for a in LIES} # nothing of him is seen left of this column
def line(c,a,x,own):
    "down to where painting a of costume c is seen at the columns x, or None: hands and the like may lie on the rock"
    if a in LEVEL: return np.full(len(x),float(LEVEL[a]))
    if a in ENDS: v=line(c,-1,x,{}); v[x<ENDS[a]]=-300; return v
    if c not in RIDGE: return None
    X,Y=np.array(RIDGE[c],np.float32).T; v=np.interp(x,X,Y); o={k:q for k,q in own.items() if q>np.interp(k+.5,X,Y)+2}
    if not o: return v
    ends=(min(own),max(own)); far=dict(o) # what lies on it at the very end of him may reach further in the drawing
    for e,d in ((ends[0],-1),(ends[1],1)):
        near=[o[k] for k in range(e-2,e+3) if k in o]
        if near: far.update({e+d*i:max(near) for i in range(0,14)})
    for i,q in enumerate(x):
        k=[far[int(np.floor(q))+d] for d in (-1,0,1) if int(np.floor(q))+d in far]
        if k: v[i]=max(v[i],max(k))
    return v
def pictures(f='/tmp/rm_all'):
    d=open(f,'rb').read(); a=0; R={}
    while a+24<=len(d):
        c,k,x,y,w,h=struct.unpack_from('<iI4i',d,a); a+=24; px=np.frombuffer(d,np.uint8,w*h,a).reshape(h,w); a+=w*h; on=np.frombuffer(d,np.uint8,w*h,a).reshape(h,w)>0; a+=w*h; R[c,k]=(x,y,px,on)
    return R
SHAPE={}
def shape(A,a,base,fl,e):
    "his whole outline as the painting has it, in pixels of the game: offset of the lattice is done by the caller"
    k=(base,fl,A[a][0],A[a][1])
    if k not in SHAPE:
        im=art(A,base); SHAPE[k]=None if im is None else (cv2.resize(im[:,::-1] if fl else im,(A[a][0],A[a][1]),interpolation=cv2.INTER_AREA)[...,3]>110)
    return SHAPE[k]
def seen(A,p,pic):
    "for every hidden person of a picture: columns, down to where he is seen there, whether he goes on below"
    x0,y0,px,on=pic; h,w=on.shape; out=[]
    for (a,ax,ay,sc,fl,cut) in p['parts']:
        aw,ah,s,z=A[a]
        if not s&16 or s&32: continue
        base,flip=struct.unpack_from('<II',z,0); e=sc/p['fine']; m=shape(A,a,base,bool(flip)!=bool(fl),e)
        if m is None: continue
        him=np.zeros((h+40,w+40),bool); ys,xs=np.nonzero(m[::2,::2]); X=np.floor(ax+(xs*2+1)*e-x0).astype(int)+20; Y=np.floor(ay+(ys*2+1)*e-y0).astype(int)+20; ok=(X>=0)&(Y>=0)&(X<w+40)&(Y<h+40); him[Y[ok],X[ok]]=True
        near=cv2.dilate(him.astype(np.uint8),np.ones((3,3),np.uint8))[20:20+h,20:20+w]>0; v=on&near; full=him
        for u in range(w):
            q=np.nonzero(v[:,u])[0]
            if not len(q): continue
            low=q[-1]+1; goes=full[low+20:,u+20].sum(); out.append((u+x0,low+y0,int(goes),a))
    return out
def ridge(A,P,R,c):
    D=collections.defaultdict(list)
    for p in P:
        if p['costume']!=c or (c,p['key']) not in R: continue
        for x,y,goes,a in seen(A,p,R[c,p['key']]):
            if goes>=2: D[x].append((y,a))
    return D
if __name__=='__main__':
    A,P=load(); R=pictures(); out={}
    for p in P:
        if (p['costume'],p['key']) not in R: continue
        for x,y,goes,a in seen(A,p,R[p['costume'],p['key']]): out.setdefault(a,{}); out[a][x]=max(y,out[a].get(x,-999))
    pickle.dump(out,open(D_+'match/seen.pkl','wb')); print(len(out),'covered paintings')
