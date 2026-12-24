# What moves in the pictures. One byte per pixel: kind * 32 + strength (0..31).
import pickle,cv2,numpy as np
SKY,PLANT,STAR,MIST=1,2,3,4
# outline around the sky, then fitted to the picture
CLOUDS={
18:[(168,0),(345,0),(345,55),(270,22),(190,65)],
22:[(0,0),(90,0),(72,40),(50,66),(0,66)],
30:[(338,0),(424,0),(424,72),(345,72)],
31:[(196,0),(290,0),(262,62),(200,62)],
32:[(130,0),(320,0),(320,78),(132,78)],
52:[(130,0),(352,0),(352,148),(140,148)],
53:[(98,8),(190,8),(180,62),(105,62)],
55:[(120,0),(320,0),(320,110),(120,150)],
56:[(0,0),(58,0),(48,90),(0,90)],
68:[(26,0),(160,0),(160,75),(26,75)],
70:[(98,0),(240,0),(200,55),(98,55)],
84:[(30,0),(320,0),(320,85),(60,85)],
89:[(20,0),(80,0),(60,50),(30,50)],
91:[(50,0),(320,0),(320,24),(60,24)],
120:[(216,82),(266,42),(312,98),(300,140),(236,140)],
105:[(0,0),(318,0),(318,50),(305,85),(100,75),(0,75)],
}
KEEP={52:[(236,68,52),(288,99,18)]}       # moons: x, y, radius
# towers and rocks that look like sky
ROCK={32:[[(212,0),(276,0),(286,80),(192,80)]],55:[[(163,0),(228,0),(256,140),(138,150)]],84:[[(124,0),(202,0),(222,40),(222,95),(110,95)]],105:[[(203,0),(219,0),(228,40),(238,84),(186,84),(195,40)],[(0,0),(30,0),(30,90),(0,90)]]}
STARS=[2,4,5,6,7,15,67,110]
# x, y where it is fixed, x, y of the loose end, width, strength
PLANTS={
18:[(560,50,530,140,18,.7),(280,75,262,110,12,.7),(130,90,60,110,14,.5)],
19:[(30,20,45,75,16,.9),(60,10,60,60,14,.8),(150,20,110,60,16,.6),(200,0,240,30,14,.6)],
21:[(20,200,20,150,16,.8),(60,200,60,150,18,.9)],
37:[(20,150,30,70,20,.8),(50,190,55,130,14,.8),(130,195,125,165,10,.8)],
39:[(30,60,70,150,14,.8),(100,120,180,170,12,.7),(330,60,355,0,16,.4)],
40:[(20,60,60,5,18,.8),(15,160,45,110,20,.8),(300,190,255,150,20,.9),(300,10,270,25,14,.8),(310,60,310,110,14,.8)],
48:[(340,10,400,60,22,.8),(440,20,420,70,18,.8),(140,40,150,120,14,.6),(210,130,215,60,12,.5),(400,70,405,150,14,.6),(60,60,55,120,12,.5)],
55:[(255,160,282,90,22,1.),(270,95,308,120,16,1.1),(262,90,250,130,10,1.)],
64:[(105,150,135,10,14,.8),(140,130,170,60,12,.8),(300,190,320,150,14,.5)],
68:[(200,0,300,60,14,.8),(300,60,360,10,14,.8),(630,0,600,45,14,.6)],
81:[(300,10,320,70,16,.6),(140,10,150,60,14,.6),(560,10,570,70,14,.6)],
84:[(200,190,150,120,16,1.),(205,150,180,125,14,1.)],
92:[(60,140,70,70,12,.4),(160,0,175,80,14,.5),(250,20,240,110,12,.4)],
101:[(200,30,215,60,8,.5)],
}
# x, y of the foot of a waterfall, half width, height, strength
MISTS={30:[(348,172,44,46,.9)],41:[(272,110,30,40,.9)],61:[(312,196,56,60,1.),(292,62,28,34,.5)],44:[(20,40,30,34,.5)]}
def life(k,img,w):
    yy,xx=np.mgrid[0:200,0:w].astype(np.float32); kind=np.zeros((200,w),np.uint8); best=np.zeros((200,w),np.float32)
    def put(n,v):
        v=np.clip(v,0,1); m=v>best; kind[m]=n; best[m]=v[m]
    if k in CLOUDS:
        p=np.zeros((200,w),np.uint8); cv2.fillPoly(p,[np.array(CLOUDS[k])],1)
        g=np.where(p>0,cv2.GC_PR_FGD,cv2.GC_BGD).astype(np.uint8); g[:3][p[:3]>0]=cv2.GC_FGD
        im=cv2.GaussianBlur(img[...,::-1].copy(),(0,0),1.)
        cv2.grabCut(im,g,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK); s=((g==1)|(g==3)).astype(np.uint8)
        s=cv2.morphologyEx(s,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        for q in ROCK.get(k,[]): cv2.fillPoly(s,[np.array(q)],0)
        for x,y,r in KEEP.get(k,[]): cv2.circle(s,(x,y),r,0,-1)
        d=cv2.distanceTransform(cv2.copyMakeBorder(s,20,0,0,0,cv2.BORDER_REPLICATE),cv2.DIST_L2,5)[20:]   # the picture ends, the sky does not
        put(SKY,np.maximum(d-1.5,0)/14)
    if k in STARS:
        a=img.max(2).astype(np.float32); med=cv2.medianBlur(img.max(2),21).astype(np.float32); med=cv2.GaussianBlur(cv2.dilate(med,np.ones((15,15))),(0,0),4)
        t=(a-cv2.medianBlur(img.max(2),5))*(med<(60 if k in (15,67,110) else 24))
        n,c=cv2.connectedComponents(cv2.dilate((t>28).astype(np.uint8),np.ones((3,3),np.uint8))); ph=np.random.RandomState(k).randint(4,32,n); ph[0]=0; put(STAR,ph[c]/31.)      # each star has a phase of its own instead of a strength
    for x0,y0,x1,y1,r,s in PLANTS.get(k,[]):
        L2=(x1-x0)**2+(y1-y0)**2; t=np.clip(((xx-x0)*(x1-x0)+(yy-y0)*(y1-y0))/L2,0,1); d=np.hypot(xx-x0-t*(x1-x0),yy-y0-t*(y1-y0))
        put(PLANT,s*.8*(.15+.85*t)*np.exp(-(d/r)**2*1.2)*np.clip(np.minimum(xx,w-1-xx)/4,0,1))
    for x,y,rx,h,s in MISTS.get(k,[]):
        up=np.clip((y-yy)/h,-.35,1.3); put(MIST,s*np.exp(-((xx-x)/rx)**2*1.6)*np.where(up<0,1+up/.35,np.clip(1-up/1.3,0,1)))
    v=np.round(best*31).astype(np.uint8); return np.where(v>0,kind*32+v,0).astype(np.uint8)
if __name__=='__main__':
    O=pickle.load(open('final.pkl','rb')); out=[];row=[];W=0; C={1:(255,255,0),2:(0,255,0),3:(0,0,255),4:(255,0,255)}
    for k in sorted(set(CLOUDS)|set(STARS)|set(PLANTS)|set(MISTS)):
        o=O[k]; v=life(k,o['img'],o['w']); im=o['img'][...,::-1].astype(np.float32); a=(v&31)/31.
        for n,c in C.items(): im=np.where(((v>>5)==n)[...,None],im*(1-.6*a[...,None])+np.array(c,np.float32)*.6*a[...,None],im)
        im=im[:,:660].astype(np.uint8); cv2.putText(im,str(k),(4,14),0,.5,(255,255,255),1)
        if W+im.shape[1]>1700: out.append(row);row=[];W=0
        row.append(im);W+=im.shape[1]
    out.append(row); cv2.imwrite('/tmp/life.png',np.vstack([np.pad(np.hstack(r),((0,0),(0,1700-sum(i.shape[1] for i in r)),(0,0))) for r in out]))
