"""the dish behind the wire: the fence is one flat thing and the land behind it another; each has its own smooth way. The wire itself is put
together from all the old pictures that show it"""
from calm import *
MV=movie('sq1'); st=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); a0,b0=262,352
O={i:cv2.resize(pic(MV,i),(w,h),interpolation=cv2.INTER_CUBIC).astype(np.float32) for i in range(a0,b0)}
E9=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
def split(i):
    g=O[i].max(2); c=cv2.morphologyEx(g,cv2.MORPH_CLOSE,E9); return g,c
G={i:split(i) for i in O}
wire={i:np.clip((c-g)/(c+14),0,1) for i,(g,c) in G.items()}; land={i:bl(c,1.5) for i,(g,c) in G.items()}
def ecc(a,b,A,mask=None,n=80):
    try: e,B=cv2.findTransformECC(a.astype(np.float32),b.astype(np.float32),A.astype(np.float32).copy(),cv2.MOTION_AFFINE,(3,n,1e-6),mask,5); return e,B
    except cv2.error: return 0.,A
def chain(I,ref,prep):
    "affine ways ref -> i"
    I2={i:prep(v) for i,v in I.items()}; X={ref:(1.,np.float32([[1,0,0],[0,1,0]]))}
    for r in (range(ref+1,b0),range(ref-1,a0-1,-1)):
        A=X[ref][1]; V=np.zeros((2,3),np.float32)
        for i in r:
            best=(0.,A)
            for s in (A+V,A):
                e,B=ecc(I2[ref],I2[i],s)
                if e>best[0]: best=(e,B)
            V=(best[1]-A)*.9; A=best[1]; X[i]=(best[0],A)
    return X
def stepwise(I,ref,prep): # from picture to picture, then once more against the average
    I2={i:prep(v) for i,v in I.items()}; X={ref:np.float32([[1,0,0],[0,1,0]])}; Q=[]
    for r,d in ((range(ref+1,b0),1),(range(ref-1,a0-1,-1),-1)):
        V=np.float32([[1,0,0],[0,1,0]])
        for i in r:
            e,B=ecc(I2[i-d],I2[i],V); Q.append(e); V=B; H3=lambda M_:np.vstack([M_,[0,0,1]]); X[i]=(H3(B)@H3(X[i-d]))[:2].astype(np.float32)
    return X,min(Q)
if __name__=='__main__':
    REF=300
    XF,q=stepwise(wire,REF,lambda v:bl(v,1.6)); print('wire step worst',round(q,3)); XL,q=stepwise(land,REF,lambda v:v); print('land step worst',round(q,3))
    for X,n in ((XF,'wire'),(XL,'land')): print(n,[(i,)+tuple(np.round(X[i][:,:2].ravel(),2))+tuple(np.round(X[i]@np.float32([320,200,1]),0)) for i in range(a0,b0,10)])
    pickle.dump((XF,XL),open('/tmp/fence.pkl','wb'))
    # the wire put together
    s=2.2; C=np.float32([[1/s,0,-160],[0,1/s,-100]]); CW,CH=int(960*s),int(600*s); N=np.zeros((CH,CW),np.float32); D_=N.copy()+1e-3
    for i in range(275,b0):
        A=(np.vstack([XF[i],[0,0,1]])@np.vstack([C,[0,0,1]]))[:2].astype(np.float32); f=lambda a:cv2.warpAffine(a.astype(np.float32),A,(CW,CH),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); c=f(np.clip(G[i][1]-25,0,160)); N+=f(wire[i])*c; D_+=c
    np.save('/tmp/wire.npy',N/D_); cv2.imwrite('/tmp/a.jpg',np.clip(N/D_*400,0,255).astype(np.uint8))
