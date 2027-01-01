"""the web that Maggie hangs in, scene 127: thick threads from her to the walls, painted anew behind her; and what holds her wrists, in every drawing of film 53
python3 web.py sheet out.png: how it looks;  python3 web.py wrists: out/act_mag_slant53.1.npz with it, what it was stays beside it as .bare.npz"""
import sys,os; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
X0,Y0,WIDE_,HIGH_=-46,-28,146,116; E=8 # of the painting, in pixels of the game from the spot of the actor, and so many of its own for each
BELT=(45.,28.7); SIZE_=.94 # where her belt is, and how large she is there
at=lambda x,y:(BELT[0]+x*SIZE_,BELT[1]+y*SIZE_)
L_,R_=at(-15.8,-20.6),at(26.3,-15.8)
DARK,WARM,GLOW=((52,24,26),(112,46,38)),((92,38,28),(186,92,44)),((150,66,26),(236,138,58))
# from the wall to her: two points, how thick there and here (pixels of the game), colours, how much it hangs through
THREADS=[((-9,-24),L_,.7,1.5,WARM,.8),((8,4),L_,.6,1.2,WARM,.5),((-10,31),at(-5,4),.8,1.7,WARM,1.5),((-34,66),at(-9,9),.9,2.,WARM,1.),((25,86),at(-1,10),1.4,2.1,GLOW,.3),((72,78),at(3,9),1.,1.9,DARK,.9),((92,64),at(4,4),.7,1.6,DARK,1.4),((95,34),R_,.6,1.3,DARK,1.3),((84,-8),R_,.7,1.5,DARK,.6),((48,-20),at(3,-13),.6,1.5,DARK,.2)]
def thread(o,a,b,w0,w1,col,sag,seed):
    "o: premultiplied rgba, float, in pixels twice as fine as those of the painting"
    k=E*2; a,b=np.float32(a),np.float32(b); a=(a-(X0,Y0))*k; b=(b-(X0,Y0))*k; n=int(np.hypot(*(b-a))); t=np.linspace(0,1,n); d=(b-a)/n; q=np.float32((-d[1],d[0])); rg=np.random.default_rng(seed); wave=cv2.GaussianBlur(rg.normal(0,1,(1,n)).astype(np.float32),(0,0),34)[0]; wave/=max(1e-3,np.abs(wave).max()); C=a+(b-a)*t[:,None]+np.float32((0,1))*(sag*k*4*t*(1-t))[:,None]+q*(wave*.35*k*np.sin(np.pi*t))[:,None]
    thick=cv2.GaussianBlur(rg.normal(0,1,(1,n)).astype(np.float32),(0,0),20)[0]; thick=1+.16*thick/max(1e-3,np.abs(thick).max()); W=(w0+(w1-w0)*t)*k/2*thick; H,Wd=o.shape[:2]; m=int(max(w0,w1)*k)+6
    x0,y0=np.maximum(0,np.floor(C.min(0)-m)).astype(int); x1,y1=int(min(Wd,C[:,0].max()+m)),int(min(H,C[:,1].max()+m)); Y,X=np.mgrid[y0:y1,x0:x1].astype(np.float32); s=np.clip(((X-a[0])*d[0]+(Y-a[1])*d[1])/(d@d)/n,0,1); i=np.clip((s*(n-1)).round().astype(int),0,n-1); v=(X-C[i,0])*q[0]+(Y-C[i,1])*q[1]; u=v/W[i]; ink=1.5
    al=np.clip(W[i]+ink-np.abs(v)+.5,0,1)*(((X-a[0])*d[0]+(Y-a[1])*d[1]>0)&((X-b[0])*d[0]+(Y-b[1])*d[1]<m*.2)); inside=np.clip(W[i]-np.abs(v)+.5,0,1); up=-u*np.sign(q[1]) if abs(q[1])>1e-3 else -u # lit from above
    fibre=.5+.5*np.sin(u*7+wave[i]*9+s*n*.035); light=np.clip(.45+.42*up+.16*(fibre-.5),0,1); lo,hi=(np.float32(c) for c in col); c=(lo+(hi-lo)*light[...,None])*(.55+.45*np.clip(s*2.2,0,1))[...,None]; shine=np.clip(1-np.abs(up-.45)/.16,0,1)*.30*(fibre>.35); c=c+(np.minimum(255,hi*1.45+16)-c)*shine[...,None]; c=np.float32((20,9,10))*(1-inside[...,None])+c*inside[...,None]
    fade=np.clip(s/.30,0,1); al=al*fade*fade*(3-2*fade); r=o[y0:y1,x0:x1]; r*=1-al[...,None]; r[...,:3]+=c*al[...,None]; r[...,3]+=al*255
def web(*_):
    o=np.zeros((HIGH_*E*2,WIDE_*E*2,4),np.float32)
    for i,q in enumerate(THREADS): thread(o,*q,100+i)
    o=cv2.resize(o,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); a=o[...,3:]/255; return np.dstack([np.where(a>.004,o[...,:3]/np.maximum(a,.004),0),o[...,3]]).clip(0,255).round().astype(np.uint8)
def wrists():
    "bands of the same stuff around both wrists: as they are held, they hardly move"
    from canon import FX,FY
    f='out/act_mag_slant53.1.npz'; keep=f[:-4]+'.bare.npz'; z=dict(np.load(keep if os.path.exists(keep) else f))
    if not os.path.exists(keep): np.savez_compressed(keep,**z)
    D=z['D'].copy(); J=z['J']; b=z['box']; P=lambda k:np.stack([J[:,k,0]*FX-b[0],J[:,k,1]*FY-b[1]],1); from scipy.ndimage import gaussian_filter1d as gf
    for wr,el,col in ((15,13,DARK),(16,14,WARM)):
        A,B=gf(P(wr),2,axis=0,mode='nearest'),gf(P(el),2,axis=0,mode='nearest')
        for i,d in enumerate(D):
            v=(B[i]-A[i])/np.hypot(*(B[i]-A[i])); q=np.float32((-v[1],v[0])); H,W=d.shape[:2]; x0,x1=int(max(0,A[i][0]-60)),int(min(W,A[i][0]+60)); y0,y1=int(max(0,A[i][1]-60)),int(min(H,A[i][1]+60)); Y,X=np.mgrid[y0:y1,x0:x1].astype(np.float32); s=(X-A[i][0])*v[0]+(Y-A[i][1])*v[1]; u=(X-A[i][0])*q[0]+(Y-A[i][1])*q[1]; r=d[y0:y1,x0:x1]; arm=r[...,3]>200
            for at_,tilt,w in ((3,.16,4.6),(12,-.12,4.2),(20,.22,4.0)): # three turns of it, not quite side by side
                e=s-at_-u*tilt; m=arm&(np.abs(u)<26); al=np.clip(w+1.6-np.abs(e)+.5,0,1)*m; ins=np.clip(w-np.abs(e)+.5,0,1); lo,hi=(np.float32(c) for c in col); light=np.clip(.62-.30*e/w-.012*np.abs(u),0,1); c=(lo+(hi-lo)*light[...,None])*ins[...,None]+np.float32((22,10,11))*(1-ins[...,None]); r[...,:3]=np.round(r[...,:3]*(1-al[...,None])+c*al[...,None])
    z['D']=D; np.savez_compressed(f,**z); print('wrists held in',len(D),'drawings')
if __name__=='__main__':
    if sys.argv[1]=='wrists': wrists()
    if sys.argv[1]=='sheet':
        w=web().astype(np.float32); z=np.load('out/act_mag_slant53.1.npz'); from canon import FX,FY; R=[]
        for i in (0,20,45):
            g=np.zeros(w.shape[:2]+(3,),np.float32)+np.float32((40,22,24)); a=w[...,3:]/255; g=g*(1-a)+w[...,:3]*a; d=z['D'][i].astype(np.float32); b=z['box']; M=np.float32([[SIZE_/FX,0,(BELT[0]-X0)*E+b[0]/FX*SIZE_],[0,SIZE_/FY,(BELT[1]-Y0)*E+b[1]/FY*SIZE_]]); d[...,:3]*=d[...,3:]/255; q=cv2.warpAffine(d,M,(g.shape[1],g.shape[0]),flags=cv2.INTER_AREA); g=g*(1-q[...,3:]/255)+q[...,:3]; R.append(g)
        cv2.imwrite(sys.argv[2],np.hstack(R).clip(0,255).astype(np.uint8)[...,::-1][:,:])
