"""the film in which he climbs on a box and pulls at a rope: both of them were drawn in green, and go. python3 ledge.py -> eleven/act_low_clean42.mp4, and fig/act_low_behind42.parts.pkl: he climbs, and the ground goes up with him"""
import sys; sys.path[:0]=['/home/claude/work/drawn']
import key,cv2,numpy as np,subprocess,pickle
D='/home/claude/work/drawn/'; EL=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*n+1,2*n+1))
def greens(a): return a[...,1]-np.maximum(a[...,0],a[...,2])
def plate(F):
    "what is behind him at each spot: the plain colour, or a side of the box"
    S=F[::7].astype(np.float32); ok=(S[...,1]>70)&(S[...,0]<S[...,1]*.3)&(S[...,2]<S[...,1]*.62)&(greens(S)>50); S[~ok]=np.nan
    with np.errstate(all='ignore'): import warnings; warnings.simplefilter('ignore'); P=np.nanmedian(S,0)
    bad=np.isnan(P[...,0]).astype(np.uint8); P=np.nan_to_num(P); return cv2.inpaint(np.clip(P,0,255).astype(np.uint8),bad,3,cv2.INPAINT_TELEA).astype(np.float32) if bad.any() else P
def clean(F):
    P=plate(F); bg=key.green(F[0]); G=np.maximum(greens(P),30.); O=[]
    for f in F:
        a=f.astype(np.float32); k=greens(a)/G; al=1-np.clip((k-.04)/.86,0,1); solid=((al>.97)&((a[...,0]>45)|(a.max(-1)<62)|(a[...,2]>a[...,1]+8))).astype(np.uint8); n,l,s,_=cv2.connectedComponentsWithStats(solid,connectivity=8); big=np.zeros(n,bool); big[1:]=s[1:,4]>900; near=cv2.dilate(big[l].astype(np.uint8),EL(2))>0
        al=np.where(near,al,0); O.append(np.clip(np.round(np.where(near[...,None],a+(bg-P)*(1-al[...,None]),bg)),0,255).astype(np.uint8))
    return np.stack(O)
def write(F,name):
    n,h,w=F.shape[:3]; p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%(w,h),'-r','24','-i','-','-c:v','libx264rgb','-qp','0','-preset','veryfast',D+'eleven/%s.mp4'%name],stdin=subprocess.PIPE); p.stdin.write(F.tobytes()); p.stdin.close(); assert p.wait()==0
if __name__=='__main__':
    F=key.frames(D+'eleven/act_low_back42.mp4'); C=clean(F); write(C,'act_low_clean42'); T=[]
    for i in range(0,len(C),8): T.append(cv2.resize(C[i],None,fx=.45,fy=.45,interpolation=cv2.INTER_AREA))
    T+=[T[0]*0]*(-len(T)%8); cv2.imwrite('/tmp/c42.jpg',np.vstack([np.hstack(T[k:k+8]) for k in range(0,len(T),8)])[...,::-1],[1,88]); print(C.shape)
