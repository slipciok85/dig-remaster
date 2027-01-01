"""a film in which somebody holds a magenta pole -> the same without it, and where it was
python3 pole.py act_low_pole18 act_low_shovel18: eleven/<second>.mp4 without a pole, fig/<second>.pole.npz: line of it in every picture, [frame][person] = x, y of a point, dx, dy (to the right), how far it goes on to the left and to the right of that point, half its width, and the middle of the left and of the right fist on it"""
import sys; sys.path[:0]=['/home/claude/work/drawn']
import key,cv2,numpy as np,subprocess
D='/home/claude/work/drawn/'
def magenta(a,least=40): r,g,b=[a[...,k].astype(int) for k in range(3)]; return (np.minimum(r,b)-g>least)&(r>90)
def skin(a): r,g,b=[a[...,k].astype(int) for k in range(3)]; return (r>165)&(g>85)&(r-b>45)&(g<r-20)&(b>55)
def hands(sk):
    "what is skin and not only a line where orange passes into pink: a finger is some pixels thick"
    n,l,s,_=cv2.connectedComponentsWithStats(sk.astype(np.uint8),connectivity=4); t=cv2.distanceTransform(sk.astype(np.uint8),cv2.DIST_L2,3); thick=np.zeros(n); np.maximum.at(thick,l.ravel(),t.ravel()); ok=(thick>=2.3)&(s[:,4]>=30); ok[0]=False; k=ok[l]; return k&(cv2.dilate((k&(t>=2)).astype(np.uint8),np.ones((5,5),np.uint8))>0)
def line(m):
    ys,xs=np.nonzero(m); P=np.stack([xs,ys],1).astype(np.float64); w=np.ones(len(P))
    for _ in range(6):
        c=(P*w[:,None]).sum(0)/w.sum(); Q=(P-c); C=(Q*w[:,None]).T@Q/w.sum(); v,V=np.linalg.eigh(C); d=V[:,1]; d=d if d[0]>0 else -d; n=np.array([-d[1],d[0]]); a=np.abs(Q@n); w=(a<max(6,1.6*np.sqrt(max(v[0],1)))).astype(float)
    # the middle of it across, everywhere the same
    u,o=Q@d,Q@n; k=np.abs(o)<14; b=np.floor(u[k]/6).astype(int); mid=[]
    for q in np.unique(b):
        z=o[k][b==q]
        if len(z)>70: mid.append((q*6+3,(np.percentile(z,3)+np.percentile(z,97))/2,(np.percentile(z,97)-np.percentile(z,3))/2))
    mid=np.array(mid); mid=mid[mid[:,2]>np.median(mid[:,2])*.85]; s,t=np.polyfit(mid[:,0],mid[:,1],1); c=c+n*t; d=d+n*s; d/=np.linalg.norm(d); return c,d,u[a<14].min(),u[a<14].max(),float(np.median(mid[:,2]))
def without(a):
    "one person: the picture without the pole, and its line"
    m=magenta(a)
    if m.sum()<400: return a,None
    n_,l,s,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); m=np.isin(l,[k for k in range(1,n_) if s[k,4]>25]); c,d,lo,hi,r=line(m); n=np.array([-d[1],d[0]]); h,w=m.shape; y,x=np.mgrid[:h,:w].astype(np.float32); u=(x-c[0])*d[0]+(y-c[1])*d[1]; v=(x-c[0])*n[0]+(y-c[1])*n[1]
    band=(np.abs(v)<=r+6.8)&(u>lo-6)&(u<hi+6); sk=skin(a)&~magenta(a,14); sk=hands(sk); near=cv2.dilate(sk.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(6,6)))>0; big=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))>0
    ink=a.max(-1)<110; S=band&big&~sk&~(ink&near&~magenta(a,14)); S|=magenta(a,30)&band
    # what lies behind it is what is seen above and below, whichever is nearer; arms are not behind it
    out=a.copy(); ys,xs=np.nonzero(S); best=np.full(len(ys),1e9); col=np.zeros((len(ys),3),np.uint8)
    for sign in (1,-1):
        open_=np.ones(len(ys),bool)
        for k in range(1,46):
            px=np.clip(np.round(xs+n[0]*sign*k).astype(int),0,w-1); py=np.clip(np.round(ys+n[1]*sign*k).astype(int),0,h-1); free=open_&~S[py,px]&~(near[py,px])&~(magenta(a[py,px],10)); q=free&(k<best); px2=np.clip(np.round(xs+n[0]*sign*(k+1.5)).astype(int),0,w-1); py2=np.clip(np.round(ys+n[1]*sign*(k+1.5)).astype(int),0,h-1); col[q]=a[py2,px2][q]; best[q]=k; open_&=~free
    left=best>1e8; out[ys,xs]=np.where(left[:,None],out[ys,xs],col)
    if left.any(): z=np.zeros((h,w),np.uint8); z[ys[left],xs[left]]=255; out=cv2.inpaint(out,z,3,cv2.INPAINT_TELEA)
    soft=cv2.medianBlur(out,5); out[S]=soft[S]
    # no pink at the fingers
    f=out.astype(int); t=(np.minimum(f[...,0],f[...,2])-f[...,1]>8)&(np.abs(v)<=r+12)&(u>lo-12)&(u<hi+12); out[...,2]=np.where(t,np.minimum(f[...,2],f[...,1]),f[...,2]).astype(np.uint8)
    # the fists on it: where skin covers the middle of it
    U=np.arange(int(lo)-4,int(hi)+5); X,Y=[np.clip(np.round(c[k]+d[k]*U[:,None]+n[k]*np.arange(-3,4)[None]).astype(int),0,(w,h)[k]-1) for k in (0,1)]; on=hands(skin(a)&~magenta(a,14))[Y,X].mean(1)>.24; on=cv2.morphologyEx(on.astype(np.uint8)[:,None],cv2.MORPH_CLOSE,np.ones((15,1),np.uint8))[:,0]>0; e=np.diff(np.r_[0,on.astype(int),0]); I=sorted([(b-a_,(a_+b-1)/2) for a_,b in zip(np.nonzero(e>0)[0],np.nonzero(e<0)[0]) if b-a_>=11])[-2:]; f1,f2=(sorted(float(U[0]+q[1]) for q in I)+[np.nan,np.nan])[:2]
    return out,(c[0],c[1],d[0],d[1],lo,hi,r,f1,f2)
if __name__=='__main__':
    F=key.frames(D+'eleven/%s.mp4'%sys.argv[1]); n,h,w=F.shape[:3]; L=np.full((n,3,9),np.nan); p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%(w,h),'-r','24','-i','-','-c:v','libx264rgb','-qp','0','-preset','veryfast',D+'eleven/%s.mp4'%sys.argv[2]],stdin=subprocess.PIPE)
    for i in range(n):
        q=F[i].copy()
        for j in range(3):
            x=j*w//3; o,l=without(F[i][:,x:x+w//3]); q[:,x:x+w//3]=o
            if l is not None: L[i,j]=l; L[i,j,0]+=x
        p.stdin.write(q.tobytes())
    p.stdin.close(); p.wait(); np.savez(D+'fig/%s.pole.npz'%sys.argv[2],L=L)
    for j in range(3): print(j,'slope',' '.join('-' if np.isnan(v[0]) else '%d'%round(-np.degrees(np.arctan2(v[3],v[2]))) for v in L[::4,j]),'width %.1f'%np.nanmedian(L[:,j,6]))
    for j in range(3): print(j,'fists',' '.join('-' if np.isnan(v[7]) else '%d'%v[7] if np.isnan(v[8]) else '%d,%d'%(v[7],v[8]) for v in L[::4,j]))
