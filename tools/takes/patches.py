"""mouths and lids out of the films, each in the place where the face of the standing drawing has it -> patches.pkl; python3 patches.py [sheet.png]
{(person, sight, state): (x, y, h x w x 5)}: colours times cover, cover, how much gives way"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,pickle
from mouths import *
PICK={'low_front':(('talk',156),None,('talk',144),('talk',36)),'low_slant':(('talk',126),('idle',108),('talk2',24),('talk2',30)),'low_side':(('talk',64),'eye',('talk',44),('talk',112)),
 'brink_front':(('talk2',42),('talk',42),('talk2',60),('talk',54)),'brink_slant':(('talk',126),('talk',156),('talk2',84),('talk2',90)),'brink_side':(('talk2',84),'eye',('talk2',66),('talk2',78)),
 'maggie_front':(('talk',90),('idle',150),('talk',126),('talk2',150)),'maggie_slant':(('talk',90),('talk',156),('talk',60),('talk2',66)),'maggie_side':(('talk',84),('idle',90),('talk',90),('talk',72))}
def white(f):
    "teeth are white, whatever the colours of his clothes have made of them"
    a=np.maximum(f[...,3:],1)/255; c=f[...,:3]/a; L=c@np.float32((.3,.55,.15)); cold=np.clip((c[...,2]-c[...,0]-4)/14,0,1)*np.clip((L-70)/40,0,1); t=np.clip(L*1.12+14,0,246)[...,None]*np.float32((1,.985,.965)); w=cold[...,None]; return np.dstack([(c*(1-w)+t*w)*a,f[...,3]])
def soft(d,box,grow,s=3.):
    m=np.zeros(d.shape,np.uint8); x0,y0,x1,y1=box; m[y0:y1,x0:x1]=(d[y0:y1,x0:x1]>26); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*grow+1,2*grow+1))); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))); return cv2.GaussianBlur(m.astype(np.float32),(0,0),s*.6)
def build(n):
    p,s=n.split('_'); R,b=takes_of(n); get=lambda t,i:face(R[t][0][i],R[t][2] if len(R[t])>2 else b,*R[t][1][i,33,:2],np.load('av1/%s.%s.face.npz'%(n,t))['M'][i]); D0=face(R['idle'][0][0],b,*R['idle'][1][0,33,:2]); small,lids,wide,round_=PICK[n]; F={0:D0,1:get(*small),3:get(*wide),4:get(*round_)}
    F={k:white(f) if k else f for k,f in F.items()}; box={'front':(36,72,92,112),'slant':(28,72,92,112),'side':(30,70,92,114)}[s]; dif=lambda a,c:np.abs(a-c).max(2); m=np.zeros((FH,FW),np.float32)
    # what an open mouth of any drawing covers belongs to all of them
    d=np.max([dif(F[k],D0) for k in (1,3,4)],0); m=soft(d,box,4); yy,xx=np.mgrid[0:FH,0:FW]; cx,cy,rx,ry={'front':(64,91,31,20),'slant':(57,90,30,19),'side':(58,90,32,19)}[s]; r=np.hypot((xx-cx)/rx,(yy-cy)/ry); m=m*np.clip((1.0-r)/.16,0,1).astype(np.float32); out={}
    for k in (0,1,3,4): out[k]=(F[k],m)
    if lids is None: # as it was painted for this view
        import takes; from canon import ref; import importlib; from make import Suits; S=Suits(new=True); c=takes.arts()[p,s]; A=lambda q:cv2.warpAffine(pre(np.dstack([np.where(q[...,3:]>0,q[...,:3]/np.maximum(q[...,3:]/255.,1e-3),0).clip(0,255),q[...,3]])),np.float32([[1/1.10,0,(R['idle'][1][0,33,0]*1.10-64)/1.10+c['middle']],[0,1/1.15,(R['idle'][1][0,33,1]*1.15-66)/1.15+c['sole']]]),(FW,FH),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP); a0,a2=A(S.art(c['art'],0).astype(np.float32)),A(S.art(c['art'],2).astype(np.float32)); g0,g=gray(D0),gray(a0); mm=np.zeros((FH,FW),np.uint8); mm[40:70,34:94]=255; cc,N=cv2.findTransformECC(g0,g,np.eye(2,3,dtype=np.float32),cv2.MOTION_TRANSLATION,(3,80,1e-5),mm,3); a0,a2=[cv2.warpAffine(q,N,(FW,FH),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP) for q in (a0,a2)]; L=a2; d=dif(a2,a0); eb=(34,44,94,72)
    elif lids=='eye': # in profile: skin over the white, and the lashes below
        L=D0.copy(); c=L[...,:3]; eye=(48,46,78,62); q=c[eye[1]:eye[3],eye[0]:eye[2]]; lum=q@np.float32((.3,.55,.15)); sat=q.max(2)-q.min(2); wh=((sat<96)&(lum>88)); n_,l,st,ce=cv2.connectedComponentsWithStats(wh.astype(np.uint8),connectivity=8); d=np.zeros((FH,FW),np.float32); eb=eye
        inside=D0[...,3][eye[1]:eye[3],eye[0]:eye[2]]>250; best=[k for k in range(1,n_) if st[k,4]>=4 and inside[l==k].all()]
        if best:
            k=max(best,key=lambda k:st[k,4]); x,y,w_,h_=st[k,:4]; X0,Y0=eye[0]+x-3,eye[1]+y-3; X1,Y1=X0+w_+7,Y0+h_+6; skin=np.median(D0[Y1+3:Y1+9,X0+4:X1+8,:3].reshape(-1,3),0); mm=np.zeros((FH,FW),np.uint8); cv2.ellipse(mm,((X0+X1)//2,(Y0+Y1)//2),((X1-X0)//2+1,(Y1-Y0)//2+1),0,0,360,255,-1); mm[:Y0+1]=0; w=cv2.GaussianBlur(mm.astype(np.float32)/255*((D0[...,:3]@np.float32((.3,.55,.15))>66)|(np.arange(FH)[:,None]>Y0+4)),(0,0),.7)[...,None]; L[...,:3]=L[...,:3]*(1-w)+skin*.93*w; ink=np.zeros((FH,FW),np.uint8); cv2.ellipse(ink,((X0+X1)//2,Y0+2),((X1-X0)//2,max(2,(Y1-Y0)//2)),0,12,168,255,1,cv2.LINE_AA); w=ink[...,None].astype(np.float32)/255; L[...,:3]=L[...,:3]*(1-w)+np.float32((40,22,22))*w; d=dif(L,D0)
    else: L=get(*lids); d=dif(L,D0); eb={'front':(38,51,92,70),'slant':(26,51,82,70),'side':(30,50,72,70)}[s]
    out[2]=(L,soft(d,eb,2,2.)); return out,D0,get
if __name__=='__main__':
    P={};O=[]
    for n in PICK:
        p,s=n.split('_'); out,D0,get=build(n); row=[D0]
        for k,(f,m) in out.items():
            if not (m>.01).any(): print(n,k,'nothing there'); continue
            ys,xs=np.nonzero(m>.01); x0,y0,x1,y1=max(0,xs.min()-1),max(0,ys.min()-1),min(FW,xs.max()+2),min(FH,ys.max()+2); P[p,s,k]=(x0,y0,np.dstack([f[y0:y1,x0:x1].clip(0,255),m[y0:y1,x0:x1,None]*255]).round().astype(np.uint8))
        lay=lambda q,k:q*(1-out[k][1][...,None])+out[k][0]*out[k][1][...,None]
        big=get(*PICK[n][2]); row+=[lay(D0,k) for k in (0,1,3,4,2)]+[big]+[lay(big,k) for k in (0,1,4)]+[np.dstack([np.repeat(out[k][1][...,None]*255,3,2),np.full((FH,FW),255.)]) for k in (0,2)]
        O.append(np.hstack([cv2.resize((q[...,:3]+np.float32((150,120,100))*(1-q[...,3:]/255)).clip(0,255).astype(np.uint8)[...,::-1],None,fx=1.25,fy=1.35,interpolation=cv2.INTER_CUBIC) for q in row]))
    pickle.dump(P,open('patches.pkl','wb')); print(len(P),'patches',sum(v[2].size for v in P.values()),'bytes')
    if len(sys.argv)>1: cv2.imwrite(sys.argv[1],np.vstack(O))
