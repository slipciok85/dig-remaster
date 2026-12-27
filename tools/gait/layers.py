import numpy as np,cv2
from view import art,bg
from rigs import R
from scipy import ndimage as nd
ORDER=['far_arm','far_leg','near_leg','torso','near_arm']
def poly(P,shape): m=np.zeros(shape,np.uint8); cv2.fillPoly(m,[np.round(np.array(P)*16).astype(np.int32)],255,cv2.LINE_AA,4); return m
def split(i,pad=60):
    "five layers of a pose, each goes on a little below what lies over it. premultiplied RGBA, all with a border of pad"
    q=np.pad(art(i),((pad,pad),(pad,pad),(0,0))); r=R[i]; h,w=q.shape[:2]; P={k:poly(np.array(r[k])+pad,(h,w))>127 for k in('far_leg','near_arm','far_arm')}
    a=q[...,3]>8; wl=np.array(r['waist'],np.float32)+pad; below=poly(np.vstack([wl,[[w,wl[-1][1]],[w,h],[0,h],[0,wl[0][1]]]]),(h,w))>127
    lab=np.where(below,3,4); lab[P['far_arm']]=1; lab[P['far_leg']]=2; lab[P['near_arm']]=5; lab[~a]=0
    # crumbs beside a limb belong to the one they touch
    for n in (3,4):
        k,l,st,_=cv2.connectedComponentsWithStats((lab==n).astype(np.uint8),connectivity=8)
        if k>2:
            big=1+st[1:,4].argmax()
            for z in range(1,k):
                if z==big: continue
                m=l==z; ring=lab[(cv2.dilate(m.astype(np.uint8),np.ones((9,9)))>0)&~m&(lab>0)&(lab!=n)]; lab[m]=np.bincount(ring).argmax() if len(ring) else 0
    for n,to in ((3,2),(4,1)): # thin lines that hang on a limb are the outline of its neighbour
        m=(lab==n).astype(np.uint8); o=cv2.dilate(cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((9,9),np.uint8)),np.ones((7,7),np.uint8)); thin=(m>0)&(o==0); k,l,st,_=cv2.connectedComponentsWithStats(thin.astype(np.uint8),connectivity=8)
        for z in range(1,k):
            c=l==z; near=cv2.dilate(c.astype(np.uint8),np.ones((13,13),np.uint8))>0; n1,n2,n5=((lab==u)&near for u in (1,2,5)); lab[c]=n if n5.sum()>n1.sum()+n2.sum() else 1 if n1.sum()>n2.sum() else 2 if n2.any() else n if n==4 else to
    col=np.where(q[...,3:]>0,q[...,:3]/np.maximum(q[...,3:],1)*255,0); L={}
    need={}
    J={k:np.array(r[k],np.float32)+pad for k in('na','fa','nl','fl')}
    disc=lambda c,rad: (np.hypot(*(np.mgrid[:h,:w][::-1]-np.array(c)[:,None,None]))<rad)
    def capsule(p,q,rad): m=np.zeros((h,w),np.uint8); cv2.line(m,tuple(int(v) for v in p),tuple(int(v) for v in q),255,int(rad*2)); return m>0
    need[2]=capsule(J['fl'][0],J['fl'][0]*.55+J['fl'][1]*.45,30)&(lab>2)               # the thigh goes on up to the hip
    need[1]=capsule(J['fa'][0],J['fa'][1],15)&(lab>1)
    need[3]=cv2.dilate((lab==3).astype(np.uint8),np.ones((23,23)))>0; need[3]&=nd.binary_erosion((lab>3)&(q[...,3]>250),iterations=3)&(np.mgrid[:h,:w][0]<wl[:,1].max()+4)
    need[4]=(lab==5)&(np.mgrid[:h,:w][0]<wl[:,1].min()+6)&(np.mgrid[:h,:w][1]<J['na'][0][0]+8)
    for n,name in enumerate(ORDER,1):
        m=lab==n; core=nd.binary_erosion(m,iterations=5) if n!=1 or m.sum()>3000 else m; o=np.zeros((h,w,4),np.float32); o[m]=q[m]
        if n in need and core.any():
            f=need[n]&~m; k_=r.get('line',14) if n==1 else 5; edge=nd.binary_dilation(f,iterations=k_)&m&(nd.binary_dilation(lab>n,iterations=k_+1)) # the line between the two belongs to what lies above
            f=f|edge if n!=3 else f; lum=col.sum(2); good=core&(lum>150 if n!=4 else lum>30); ix=nd.distance_transform_edt(~good,return_distances=False,return_indices=True); c=col[ix[0],ix[1]]; c=cv2.blur(c.astype(np.float32),(7,7)); o[f]=np.dstack([c,np.full((h,w),255,np.float32)])[f]
        L[name]=o
    return L,J,lab
if __name__=='__main__':
    import sys; rows=[]
    for i in map(int,sys.argv[1:]):
        L,J,lab=split(i); r=[bg(L[k],150) for k in ORDER]; 
        for im,k in zip(r,('fa','fl','nl',None,'na')):
            if k:
                for a,b in zip(J[k],J[k][1:]): cv2.line(im,tuple(int(v) for v in a),tuple(int(v) for v in b),(0,255,0),2)
        rows.append(np.hstack([cv2.resize(x,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA) for x in r]))
    W=max(r.shape[1] for r in rows); cv2.imwrite('/tmp/l.jpg',np.vstack([np.pad(r,((0,0),(0,W-r.shape[1]),(0,0))) for r in rows])[...,::-1])
