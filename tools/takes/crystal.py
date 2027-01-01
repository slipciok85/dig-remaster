"""act_low_slant30.0 with an end of its own: he holds the crystal low, it goes to pieces in his hand, and he gets up with empty hands -> act_low_slant30.3
Nothing is drawn here: the drawings are those of the film, and where the crystal was there is nothing any more"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
D_='/home/claude/work/drawn/out/'
def gem(q):
    "the crystal and the ink around it that does not belong to the hand: 0..1"
    r,g,b,a=[q[...,k].astype(int) for k in range(4)]; m=(a>90)&(g>r+22)&(g>b+12); n,l,st,_=cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8)),connectivity=8)
    if n<2: return np.zeros(m.shape,np.float32)
    k=1+int(np.argmax(st[1:,4])); m&=l==k; near=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))>0
    skin=(a>90)&(r>150)&(g>70)&(r>g+30); other=(a>90)&(r>110)&(b<70)&~skin; cloth=(a>90)&(b>r+14)&(b>40) # what the ink may belong to
    hand=cv2.distanceTransform((~(skin|other|cloth)).astype(np.uint8),cv2.DIST_L2,5); mine=cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5)
    ink=near&~skin&~other&~cloth&~m&(a>0)&(mine<hand+.5); x=(m|ink).astype(np.uint8); return np.clip(cv2.GaussianBlur(x.astype(np.float32),(0,0),.8)*1.5-.1,0,1)*(cv2.dilate(x,np.ones((3,3),np.uint8))>0)
def without(q,much=1.):
    m=gem(q)*much; o=q.copy(); o[...,3]=np.round(q[...,3]*(1-m)).astype(np.uint8); o[o[...,3]<6]=0
    if much>=1: # and no crumbs of its outline
        n,l,st,_=cv2.connectedComponentsWithStats((o[...,3]>0).astype(np.uint8),connectivity=8); k=1+int(np.argmax(st[1:,4]))
        for i in range(1,n):
            if i!=k and st[i,4]<400: o[l==i]=0
    return o
def main(last=37,fade=7,down=18,mids=6):
    "stands .. squats and holds it | it goes | on to the squat of another film, in which his hands are empty, and up"
    import mid
    z,y=np.load(D_+'act_low_slant30.0.npz'),np.load(D_+'act_low_slant2.1.npz'); A,B=z['box'],y['box']; b=(min(A[0],B[0]),min(A[1],B[1]),max(A[2],B[2]),max(A[3],B[3])); H,W=b[3]-b[1],b[2]-b[0]
    def put(q,o): r=np.zeros((H,W,4),np.uint8); r[o[1]-b[1]:o[1]-b[1]+q.shape[0],o[0]-b[0]:o[0]-b[0]+q.shape[1]]=q; return r
    E=[put(z['D'][i],A) for i in range(last)]; J=[z['J'][i] for i in range(last)]; hold=put(z['D'][last],A); bare=without(hold)
    for j in range(fade): E.append(without(hold,(j+1)/fade) if j<fade-1 else bare); J.append(z['J'][last])
    E+=[bare]*3; J+=[z['J'][last]]*3; C=put(y['D'][down],B); s=lambda x:x*x*(3-2*x); X=[s((k+1)/(mids+1)) for k in range(mids)]; E+=list(mid.between([(bare,C,float(x)) for x in X],1)); J+=[z['J'][last]*(1-x)+y['J'][down]*x for x in X]
    E+=[put(y['D'][i],B) for i in range(down,-1,-1)]; J+=[y['J'][i] for i in range(down,-1,-1)]; E=np.stack(E)
    np.savez_compressed(D_+'act_low_slant30.3.npz',D=E,J=np.stack(J).astype(np.float32),t=np.arange(len(E),dtype=float),box=np.int32(b)); print(len(E),'drawings; it is gone from',last+fade,'on, he gets up from',last+fade+3+mids)
def never():
    "the same film without it, from the beginning: 30.4"
    z=np.load(D_+'act_low_slant30.1.npz'); np.savez_compressed(D_+'act_low_slant30.4.npz',D=np.stack([without(q) for q in z['D']]),**{k:z[k] for k in z.files if k!='D'}); print(len(z['D']),'drawings without it')
if __name__=='__main__': main(); never()
