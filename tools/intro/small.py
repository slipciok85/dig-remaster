"the shuttle while it is far away: the painted one, led along its way as one thing"
from render import *
D_=np.float64([(2345,4.9,159.6,99.4),(2375,8,159.4,99.4),(2400,11.8,159.2,99.4),(2420,17,158.6,99.4),(2431,20.7,156.8,99.1),(2440,25.8,154.9,99.9),(2450,33,151.5,100.6),(2459,43.,146.3,100.8)]); u=(D_[:,0]-2400)/60; wt=np.float64([1,1,1,1,4,1,1,4]); fs=np.polyfit(u,np.log(D_[:,1]),4,w=wt); fx=np.polyfit(u,D_[:,2],4,w=wt); fy=np.polyfit(u,D_[:,3],3,w=wt); print(np.exp(np.polyval(fs,u)).round(1),np.polyval(fx,u).round(1),np.polyval(fy,u).round(1))
A={2431:(706.,535.,93.),2459:(658.,544.,194.)}; SP={}
for k,(x,y,wd) in A.items():
    p=np.clip(painted(k).astype(np.float32)-9,0,None)*1.05; e=1-np.clip((np.hypot((Xf:=np.mgrid[0:H,0:W][1]-x)/(wd*.56),(np.mgrid[0:H,0:W][0]-y+(.17 if k==2431 else .28)*wd)/(wd*(.47 if k==2431 else .68)))-.9)/.12,0,1); SP[k]=p*e[...,None].astype(np.float32)
st=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def put_(q,t):
    v=(t-2400)/60; s=float(np.exp(np.polyval(fs,v)))*4.5; x=np.polyval(fx,v)*4.5; y=np.polyval(fy,v)*5.4; a=st(t,2446,2453); Y,X=np.mgrid[0:H,0:W].astype(np.float32); r=np.hypot((X-x)/(s*.62+9),(Y-y+.2*s)/(s*.72+9)); q=q.astype(np.float32)*np.clip((r-.9)/.18,0,1)[...,None]; o=0
    for k,c in ((2431,1-a),(2459,a)):
        if c<=0: continue
        kx,ky,kw=A[k]; z=s/kw; M_=np.float32([[z,0,x-z*kx],[0,z,y-z*ky]]); S_=SP[k] if z>.6 else cv2.GaussianBlur(SP[k],(0,0),.42/z); o=o+c*cv2.warpAffine(S_,M_,(W,H),flags=cv2.INTER_LINEAR if z<1.2 else cv2.INTER_CUBIC)
    g=1. if t<2445 else 1.; return np.maximum(q,o*g).clip(0,255).astype(np.uint8)
if __name__=='__main__':
    R=[]
    for n0,out in ((2345,'08b_2345'),(2431,'08b_2431')):
        v=cv2.VideoCapture(f'part2/08_{n0}.mp4'); p=writer('part2/'+out); n=0
        while True:
            ok,q=v.read()
            if not ok: break
            t=n0+n/2; q=put_(q,t); p.stdin.write(q.tobytes())
            if t in (2350,2380,2400,2420,2431,2440,2445,2448,2450,2452,2455,2458.5): R.append(np.vstack([cv2.resize(pic(movie('sq1'),int(t))[60:135,100:200],(600,540),interpolation=0),cv2.resize(q[324:729,450:900],(600,540),interpolation=3)]))
            n+=1
        done(p,'part2/'+out)
    cv2.imwrite('/tmp/a.jpg',np.vstack([np.hstack(R[:6]),np.hstack(R[6:12])]))
