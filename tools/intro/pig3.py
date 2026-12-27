"""the movie with the arm: a painted bay that never moves, and before it the arm and the container, cut out along their edges,
each led as one firm body along a smooth way"""
from pig2 import *
ARM={7:[(330,0),(436,112),(434,145),(615,335),(624,360),(671,380),(676,397),(699,419),(771,402),(850,347),(894,280),(900,201),(833,140),(715,0)],
14:[(229,0),(338,140),(360,140),(500,325),(497,333),(642,520),(679,576),(735,559),(807,509),(869,436),(830,386),(676,196),(655,205),(511,0)],
20:[(218,0),(389,233),(414,225),(542,407),(526,418),(643,585),(676,630),(699,641),(760,627),(827,585),(853,529),(827,485),(704,295),(676,306),(548,125),(568,110),(497,0)],
34:[(280,0),(300,40),(300,110),(340,170),(400,205),(440,230),(478,262),(452,295),(640,535),(650,530),(738,662),(735,680),(750,700),(832,832),(1008,716),(1000,712),(915,585),(905,598),(790,450),(800,425),(637,165),(610,178),(600,190),(560,60),(540,0)],
41:[(228,0),(247,78),(312,130),(378,163),(419,186),(387,202),(579,449),(599,443),(697,599),(690,618),(710,651),(758,723),(846,833),(1020,740),(957,612),(862,501),(853,514),(729,352),(738,326),(573,78),(553,98),(521,0)],
48:[(233,0),(357,156),(376,150),(520,345),(507,354),(539,391),(643,495),(800,287),(708,234),(689,228),(526,13),(513,0)]}
BOX={34:[(470,1090),(605,998),(608,984),(1140,633),(1150,645),(1262,567),(1262,540),(1275,522),(1310,515),(1345,517),(1388,540),(1450,502),(1450,1090)],
41:[(248,1090),(254,1045),(270,1015),(300,995),(345,990),(505,903),(506,885),(1042,521),(1060,522),(1204,440),(1204,405),(1224,394),(1269,381),(1310,395),(1320,425),(1380,385),(1450,344),(1450,1090)],
48:[(-10,762),(181,622),(187,605),(845,169),(865,172),(1014,82),(1014,50),(1034,16),(1066,6),(1099,30),(1100,62),(1190,0),(1205,-10),(1450,-10),(1450,897),(1230,1090),(-10,1090)],
55:[(-10,-10),(1450,-10),(1450,236),(380,1090),(-10,1090)],61:[(-10,-10),(968,-10),(-10,774)]}
def poly(p,s=16): m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.int32(np.float32(p)*s)],255,cv2.LINE_AA,4); return bl(m.astype(np.float32)/255,1.0)
AF=np.float32([[W/w,0],[0,H/h]])
def track(polys,a,b,base,reach=8,hide=None):
    "for every painting and picture the affine way painting -> picture, in full-size points; found in the old pictures"
    E={i:bl(gray(S[i].clip(0,255).astype(np.uint8)).astype(np.float32),1.2) for i in range(a,b)}; sift=cv2.SIFT_create(3000,contrastThreshold=.008); X={}; 
    for k,p in polys.items():
        m=cv2.resize(poly(p),(w,h),interpolation=cv2.INTER_AREA); m=(cv2.erode((m>.9).astype(np.uint8),np.ones((5,5)))*255)
        if hide is not None and k in hide: m[cv2.resize(poly(hide[k]),(w,h))>.05]=0
        e8=E[k].astype(np.uint8); ka,da=sift.detectAndCompute(e8,m)
        for r in (range(k,b),range(k-1,a-1,-1)):
            A=np.float32([[1,0,0],[0,1,0]]); V=np.zeros((2,3),np.float32); last=None
            for i in r:
                if abs(i-k)>reach: break
                if i==k: X[k,i]=(A.copy(),0.); last=A; continue
                kb,db=sift.detectAndCompute(E[i].astype(np.uint8),None); c=[A,A+V]
                if da is not None and db is not None and len(ka)>6 and len(kb)>6:
                    z=[(ka[u.queryIdx].pt,kb[u.trainIdx].pt) for u,v in cv2.BFMatcher().knnMatch(da,db,k=2) if u.distance<.8*v.distance]
                    if len(z)>6:
                        z=np.float32(z); g=np.c_[z[:,0],np.ones(len(z))]@A.T; near=np.hypot(*(g-z[:,1]).T)<60; z=z[near]
                        if len(z)>6:
                            F,ok=cv2.estimateAffine2D(z[:,0].copy(),z[:,1].copy(),method=cv2.RANSAC,ransacReprojThreshold=3.)
                            if F is not None and ok.sum()>6 and abs(np.linalg.det(F[:,:2])-1)<.5: c.append(F.astype(np.float32))
                best=None
                for F in c:
                    for mode in (None,cv2.MOTION_TRANSLATION,cv2.MOTION_AFFINE):
                        G=F.copy()
                        if mode is not None:
                            try:
                                if mode==cv2.MOTION_TRANSLATION:
                                    wk=cv2.warpAffine(E[i],F,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); t=np.float32([[1,0,0],[0,1,0]]); _,t=cv2.findTransformECC(E[k],wk,t,mode,(3,40,1e-4),m,5); G=F.copy(); G[:,2]+=F[:,:2]@t[:,2]
                                else: _,G=cv2.findTransformECC(E[k],E[i],F.copy(),mode,(3,60,1e-5),m,5)
                            except cv2.error: continue
                        back_=cv2.warpAffine(E[i],G,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); inn=cv2.warpAffine(np.ones((h,w),np.uint8),G,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0; o=(m>0)&inn
                        if o.sum()<1500: continue
                        e=float(np.minimum(np.abs(back_-E[k])[o],50).mean())+(.0 if abs(np.linalg.det(G[:,:2])-1)<.45 else 50)
                        if best is None or e<best[0]: best=(e,G)
                if best is None: break
                e,G=best; V=(G-A)*.8; A=G; X[k,i]=(A.copy(),e)
    return X
if __name__=='__main__':
    XA=track(ARM,1,53,None,12,None); XB=track(BOX,33,72,None,9); pickle.dump((XA,XB),open('/tmp/pigtrack.pkl','wb'))
    for X,D_ in ((XA,ARM),(XB,BOX)):
        for k in D_:
            c=np.mean(np.clip(D_[k],0,[W,H]),0)/[W/w,H/h]; print(k,[(i,)+tuple((A@np.r_[c,1]).round(1))+(round(float(np.linalg.det(A[:,:2])),2),round(e,1)) for (kk,i),(A,e) in sorted(X.items()) if kk==k])
