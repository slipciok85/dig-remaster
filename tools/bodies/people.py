# The painted people: cuts the sheets of n/ into 30 poses for each. -> people.pkl {who: [RGBA premultiplied, natural size, scale to 64 lines]}
import cv2,numpy as np,pickle,os
def cut(fn):
    a=cv2.imread(fn,-1).astype(np.float32); own=a[...,3]/255 if a.shape[2]==4 else None; a=a[...,2::-1].copy()
    if own is not None and own.min()<.5: al=own
    else: g=a[...,1]-np.maximum(a[...,0],a[...,2]); al=np.clip(1-(g-40)/110,0,1)
    a[...,1]=np.minimum(a[...,1],np.maximum(a[...,0],a[...,2])+4)
    n,l,st,ce=cv2.connectedComponentsWithStats((al>.5).astype(np.uint8)); big=[i for i in range(1,n) if st[i,4]>5000]; assert len(big)==10,(fn,len(big),[st[i,4] for i in big])
    big.sort(key=lambda i:ce[i][1]); big=sorted(big[:5],key=lambda i:ce[i][0])+sorted(big[5:],key=lambda i:ce[i][0]); out=[]
    for i in big:
        x,y,w,h=st[i,:4]; x-=3;y-=3;w+=6;h+=6; x0,y0=max(0,x),max(0,y); m=cv2.dilate((l[y0:y+h,x0:x+w]==i).astype(np.uint8),np.ones((3,3))); A=al[y0:y+h,x0:x+w]*m; out.append(np.dstack([a[y0:y+h,x0:x+w]*A[...,None],A*255]))
    return out
if __name__=='__main__':
    P={}; H=lambda q:np.where((q[...,3]>127).any(1))[0].ptp()+1 if hasattr(np.ndarray,'ptp') else int(np.ptp(np.where((q[...,3]>127).any(1))[0]))+1
    for who in('low','brink','mag'):
        S=[cut(f'n/{who}{k}.png') for k in range(1,16) if os.path.exists(f'n/{who}{k}.png')]; s1=np.mean([H(S[0][i]) for i in range(4 if who=='brink' else 5,9)]); s2=np.mean([H(S[1][i]) for i in(0,5,9)]); P[who]=(S,s1,s2); print(who,s1,s2,[[H(q) for q in t] for t in S[2:]])
    pickle.dump(P,open('people.pkl','wb')); rows=[]
    for who in P:
        for S in P[who][0]:
            r=np.full((340,2300,3),(112,72,100),np.float32); x=0
            for q in S: h,w=q.shape[:2]; h=min(h,340); w=min(w,2300-x); r[340-h:,x:x+w]=q[:h,:w,:3]+r[340-h:,x:x+w]*(1-q[:h,:w,3:]/255); x+=228
            rows.append(r)
    cv2.imwrite('/tmp/sut/pp.jpg',cv2.resize(np.vstack(rows)[...,::-1].clip(0,255).astype(np.uint8),None,fx=.75,fy=.62,interpolation=cv2.INTER_AREA))
