"who goes to the side is seen from the side: the heads that were painted in profile for other poses, on the necks of the walking figures"
import numpy as np,cv2
# body: (painting of the head, mirrored, its outline down to the neck, where its chin goes, chin, size, what of the old head goes)
P={51:(308,1,[(95,-8),(215,-8),(215,60),(189,61),(178,70),(165,79),(152,88),(141,86),(95,86)],(120,77),(72,79),1.03,[(20,-12),(220,-12),(220,57),(147,55),(143,54),(134,62),(120,70),(106,78),(98,82),(93,85),(20,89)]),
 115:(138,0,[(45,-8),(178,-8),(178,65),(151,66),(141,74),(128,79),(119,79.5),(111,81.5),(102,84),(97,85.5),(45,86)],(80,83),(98.5,82),1.,[(40,-12),(230,-12),(230,65),(170,64),(160,62),(142,70),(130,75),(122,80),(118,85),(40,85)]),
 184:(315,0,[(50,-8),(196,-8),(196,85),(165,84),(146,80.5),(134,82),(120,86),(105,87),(50,87)],(90,83),(101,83),.97,[(30,-12),(240,-12),(240,85),(163,82),(153,78),(138,77),(123,79),(116,82),(30,89)])}
def soft(L,sh,S,s): m=np.zeros(sh,np.uint8); cv2.fillPoly(m,[np.round((np.array(L,float)+S)*16).astype(np.int32)],255,cv2.LINE_AA,4); return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),s)
def made(i,states0):
    src,mir,cut,a,b,k,gone=P[i]; B,H=states0(i),states0(src); o=[]
    for t in range(len(B)):
        q=B[t].astype(np.float32); h=H[min(t,len(H)-1)].astype(np.float32); h=np.ascontiguousarray(h[:,::-1]) if mir else h; pad=40
        q=np.pad(q,((pad,0),(pad,pad),(0,0))); 
        if src==138: # the collar of that shirt is not wanted, nor the line around it
            Y,X=np.mgrid[:h.shape[0],:h.shape[1]]; c=h[...,:3]; blue=((c[...,2]>c[...,0]-6)&(h[...,3]>60)&(((Y>79)&(X<108))|((Y>58)&(X>146)&(c.max(2)>70)))).astype(np.uint8); blue=cv2.dilate(blue,np.ones((3,3),np.uint8))&((Y>83)|(X>146)).astype(np.uint8); h=h*(1-cv2.GaussianBlur(blue.astype(np.float32),(0,0),.7))[...,None]
        h=h*soft(cut,h.shape[:2],(0,0),1.6)[...,None]; M=np.float32([[k,0,b[0]+pad-k*a[0]],[0,k,b[1]+pad-k*a[1]]]); h=cv2.warpAffine(h,M,(q.shape[1],q.shape[0]),flags=cv2.INTER_CUBIC).clip(0,255); h[...,:3]=np.minimum(h[...,:3],h[...,3:])
        g=soft(gone,q.shape[:2],(pad,pad),.8); q=q*(1-g)[...,None]; q=h+q*(1-h[...,3:]/255); o.append(q)
    return [x[pad:,pad:-pad].round().clip(0,255).astype(np.uint8) for x in o]
