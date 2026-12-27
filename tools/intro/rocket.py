"the start of the rocket: the camera stands still, so the land is one painting; the clock is put together from its painted segments, only fire, smoke and their mirror move"
import sys
from render import *
A0,A1=1081,1647; M_=movie('sq1'); S=np.stack([pic(M_,i) for i in range(A0,A1)]); REF=np.median(S[70:350:3],0).astype(np.float32)
k=cv2.resize(painted(1105),(W,H)).astype(np.float32); lr=cv2.resize(REF,(w,h),interpolation=cv2.INTER_AREA) if (w,h)!=(320,200) else REF
PL=(k+cv2.resize(bl(lr-cv2.resize(k,(w,h),interpolation=cv2.INTER_AREA),9.),(W,H),interpolation=cv2.INTER_CUBIC)).clip(0,255)
# the clock
bx=np.zeros((H,W),np.float32); cv2.fillPoly(bx,[np.int32([(700,846),(1058,850),(1052,936),(682,932)])],1); bx=cv2.GaussianBlur(bx,(0,0),4)[...,None]; PL=PL*(1-bx)+(k*.93)*bx
g=k.max(2); n,l,st,_=cv2.connectedComponentsWithStats((g>170).astype(np.uint8),connectivity=4)
def seg(x,y): q=l[y-2:y+3,x-2:x+3]; v=np.bincount(q[q>0]).argmax(); return cv2.GaussianBlur(cv2.dilate((l==v).astype(np.float32),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))),(0,0),.7)
sh=lambda a,d:np.roll(a,d,1); one={'a':seg(1032,858),'b':seg(1043,872),'c':seg(1037,903),'d':seg(1021,917),'f':seg(1017,872),'g':seg(1026,886)}; ten={'a':seg(987,858),'b':seg(998,872),'d':seg(975,917),'e':seg(965,902),'g':seg(981,886)}
al=np.zeros((H,W),np.uint8); al[cv2.dilate(sum(list(one.values())+list(ten.values())+[seg(1010,902) if l[902,1010] else sh(ten['e'],46)]),np.ones((5,5)))>.05]=255; EM=cv2.inpaint(PL.clip(0,255).astype(np.uint8),al,4,cv2.INPAINT_TELEA).astype(np.float32); EM=np.where(cv2.dilate(al,np.ones((3,3)))[...,None]>0,cv2.GaussianBlur(EM,(0,0),2),EM)
SP={}
for s in 'abcdefg':
    if s in one: a,c=one[s],k*.93
    else: a,c=sh(ten[s],46),sh(k*.93,46)
    SP[0,s]=(a,c)
    if s in ten: a,c=ten[s],k*.93
    else: a,c=sh(one[s],-46),sh(k*.93,-46)
    SP[1,s]=(a,c)
LIT={'0':'abcdef','1':'bc','2':'abged','3':'abgcd','4':'fgbc','5':'afgcd','6':'afgedc','7':'abc','8':'abcdefg','9':'abcdfg'}
def digits(num,left1):
    o=EM.copy()
    for d,ch in ((1,num[0]),(0,num[1])):
        lit='ef' if d==1 and ch=='1' else LIT[ch]; gl=np.zeros((H,W),np.float32)
        for s in lit: gl+=SP[d,s][0]
        o+=cv2.GaussianBlur(gl,(0,0),6)[...,None]*np.float32([10,26,34])
        for s in lit: a,c=SP[d,s]; o=o*(1-a[...,None])+c*a[...,None]
    return o
# which number: the segments in the old pictures
C={'a':(1032,858),'b':(1043,872),'c':(1037,903),'d':(1021,917),'e':(1010,902),'f':(1017,872),'g':(1026,886)}; big=lambda a:cv2.GaussianBlur(cv2.resize(a,(W,H),interpolation=cv2.INTER_LINEAR),(0,0),2)
def read(i):
    q=big(S[i-A0][155:174,205:242].astype(np.float32)) if 0 else cv2.resize(S[i-A0][150:180].astype(np.float32).max(2),(W,162)); r=''
    for d in (1,0):
        v={s:q[int(y-810)-3:int(y-810)+4,x-46*d-3:x-46*d+4].mean() for s,(x,y) in C.items()}; bg=np.mean([q[int(y-810)-2:int(y-810)+3,x-46*d-3:x-46*d+4].mean() for x,y in ((1030,872),(1024,902))]); best=max(LIT if d==0 else '012',key=lambda c:np.mean([v[s] for s in ('ef' if d and c=='1' else LIT[c])])-np.mean([v[s] for s in v if s not in ('ef' if d and c=='1' else LIT[c])]+[bg])); r+=best
    return r
CL=[(1081,29),(1097,28),(1109,27),(1122,26),(1133,25),(1145,24),(1158,23),(1170,22),(1181,21),(1193,20),(1205,19),(1216,18),(1228,17),(1241,16),(1252,15),(1263,14),(1275,13),(1288,12),(1300,11),(1313,10),(1326,9),(1339,8),(1353,7),(1367,6),(1378,5),(1389,4),(1402,3),(1414,2),(1426,1),(1439,0),(1450,1),(1462,2),(1474,3),(1486,4),(1498,5),(1510,6),(1524,7),(1536,8),(1550,9),(1562,10),(1575,11),(1587,12),(1598,13),(1610,14),(1622,15),(1634,16)]
def film():
    import halves as Q
    Q.DARK=0; Q.SIZES=((512,384),); FL=[1081,1191,1301,1411,1449,1474,1498,1548,1572,1597,1621,1647]; st=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); B0=1449
    mean=S.reshape(len(S),-1).mean(1); fade=lambda i:float(np.clip(mean[i-A0]/np.median(mean[70:350]),0,1)) if i<1125 else 1.
    fd=np.array([fade(i) for i in range(A0,1126)]); fd=np.maximum.accumulate(np.convolve(np.pad(fd,2,'edge'),np.ones(5)/5,'valid')); fd/=fd[-1]
    keep=1-cv2.GaussianBlur(cv2.dilate((bx[...,0]>.02).astype(np.float32),np.ones((5,5))),(0,0),2); rs=cv2.GaussianBlur(REF,(0,0),1.3)
    def moving(i):
        if i<B0 or i>=A1: return np.zeros((H,W),np.float32)
        d=np.abs(cv2.GaussianBlur(S[i-A0].astype(np.float32),(0,0),1.3)-rs).max(2); q=cv2.dilate(st(d,3.5,10.).astype(np.float32),np.ones((5,5))); q=cv2.GaussianBlur(q,(0,0),2.2); return cv2.resize(q,(W,H),interpolation=cv2.INTER_CUBIC).clip(0,1)*keep*(st(i,B0-1,B0+4))
    v=None; cur=None; num=None; q0=None
    def old(i,mem={}):
        f=max(x for x in FL if x<=i)
        if mem.get('f')!=f: mem.update(f=f,v=cv2.VideoCapture(f'part/06_{f:04}.mp4'),n=0)
        while True:
            o,p=mem['v'].read(); mem['n']+=1
            if (mem['n']-1)//2==i-f and (mem['n']-1)%2==0: return p
    p=writer('part2/06b_1081'); P0=None; m0=None; R=[]
    for i in range(A0,A1):
        c=[n for a,n in CL if a<=i][-1]
        if c!=num: num=c; base=digits('%02d'%c,0).clip(0,255); b8=base.astype(np.uint8)
        if i<1125: a=fd[i-A0]; b=fd[min(i-A0+1,len(fd)-1)]; out=[(base*a).astype(np.uint8),(base*(a+b)/2).astype(np.uint8)]
        elif i<B0: out=[b8,b8]
        else:
            if P0 is None: P0,m0=old(max(i,B0)),moving(i)
            P1=old(i+1) if i+1<A1 else None; m1=moving(i+1) if P1 is not None else m0; out=[]
            for q,m in ((P0,m0),(Q.half(P0,P1)[0] if P1 is not None else P0,(m0+m1)/2)): m=m[...,None]; out.append((base*(1-m)+q*m+.5).clip(0,255).astype(np.uint8))
            P0,m0=P1,m1
        for o in out: p.stdin.write(o.tobytes())
        if i in (1085,1150,1430,1452,1460,1476,1490,1510,1530,1570,1610,1640): R.append(cv2.resize(out[1],(800,600),interpolation=3))
    done(p,'part2/06b_1081'); cv2.imwrite('/tmp/a.jpg',np.vstack([np.hstack(R[k_:k_+4]) for k_ in (0,4,8)]))
if __name__=='__main__' and sys.argv[1]=='film': film()
if __name__=='__main__' and sys.argv[1]=='read':
    L=[]; p=None
    for i in range(A0,A1):
        r=read(i)
        if r!=p: L.append((i,r)); p=r
    print(L); print(w,h); cv2.imwrite('/tmp/a.jpg',np.vstack([np.hstack([digits(q,0)[790:950,660:1080] for q in ('29','18','07')]),np.hstack([digits(q,0)[790:950,660:1080] for q in ('16','14','03')]),np.hstack([digits(q,0)[790:950,660:1080] for q in ('25','00','12')])])); cv2.imwrite('/tmp/b.jpg',np.hstack([PL.clip(0,255),cv2.resize(REF,(W,H),interpolation=0)]))
