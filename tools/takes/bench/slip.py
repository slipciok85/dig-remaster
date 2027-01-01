"how much a foot slides that stands on the ground: walks to one side and follows the boot on the pictures"
import sys,subprocess,numpy as np,cv2,re
def run(who,view,fine=1.0,run=False):
    d={'front':(0,1),'slant':(-1,1),'side':(-1,0),'back':(-1,-1),'behind':(0,-1)}[view]; L=900*(3 if run else 1); g=np.hypot(d[0],d[1]); dx,dz=d[0]/g*L/8,d[1]/g*L/8*.354
    f={'front':0,'slant':45,'side':90,'back':135,'behind':180}[view]; a='F:%d T:.3 W:%.2f,%.2f%s T:.6'%(f,dx,dz,',run' if run else ''); o=subprocess.run(['python3','w.py','sl_%s_%s'%(who,view),who,str(fine)]+a.split(),capture_output=True,text=True); return o.stdout
def follow(who,view,fine=1.0,run=False):
    n,H,W=np.load('/tmp/sl_%s_%s.size.npy'%(who,view)); v_=cv2.VideoCapture('/tmp/sl_%s_%s.mp4'%(who,view)); F=[v_.read()[1] for _ in range(n)]; Lg=[l.split() for l in open('/tmp/sl_%s_%s.log'%(who,view))]; R=[]
    ox,oy=W/2,H*.86; k='3.' if run else '2.'
    for i in range(1,n):
        q,r=Lg[i-1],Lg[i]
        if not(q[3].startswith(k) and r[3].startswith(k)): continue
        number=int(r[5]); mir=int(r[7]); cnt=60 if not run else 40; ph=number/cnt; 
        for s,o in ((0,0.),(1,.5)): # drawing's own foot
            p=(ph+o)%1; lo,hi=((.06,.5) if not run else (.09,.26))
            if not lo<p<hi: continue
            # the foot on the picture: from the log
            x=(float(r[13+3*0+0]) if False else 0)
            person=1-s if mir else s; fx,fz=(float(r[15]),float(r[16])) if person==0 else (float(r[17]),float(r[18])); X=ox+fx*fine; Y=oy+(float(r[13])*8+fz*.354)*fine
            w,h=int(34*fine),int(20*fine); x0,y0=int(X)-w,int(Y)-int(26*fine); A=F[i-1,y0-6:y0+h+6,x0-8:x0+2*w+8].astype(np.float32).mean(2); B=F[i,y0:y0+h,x0:x0+2*w].astype(np.float32).mean(2)
            if A.shape[0]<h+12 or B.shape!=(h,2*w): continue
            m=cv2.matchTemplate(A,B,cv2.TM_SQDIFF); _,_,(mx,my),_=cv2.minMaxLoc(m); sx=sy=0.
            if 0<mx<m.shape[1]-1: a,b,c=m[my,mx-1:mx+2]; sx=(a-c)/(2*(a-2*b+c)+1e-9)
            if 0<my<m.shape[0]-1: a,b,c=m[my-1:my+2,mx]; sy=(a-c)/(2*(a-2*b+c)+1e-9)
            R.append((p,s,-(mx+sx-8)/fine,-(my+sy-6)/fine))
    return np.array(R)
if __name__=='__main__':
    rr='run' in sys.argv; 
    for a in [q for q in sys.argv[1:] if q!='run']:
        w,v=a.split('_'); run(w,v,run=rr); R=follow(w,v,run=rr); out=[]
        for s in (0,1):
            q=R[R[:,1]==s]
            if len(q)<4: out.append('-'); continue
            b=np.linspace(q[:,0].min(),q[:,0].max()+1e-3,6); out.append(' '.join('%+.1f/%+.1f'%tuple(np.median(q[(q[:,0]>=b[i])&(q[:,0]<b[i+1])][:,2:],0)) if ((q[:,0]>=b[i])&(q[:,0]<b[i+1])).any() else '  .  ' for i in range(5)))
        print('%-7s %-6s a picture, x/y in px of the paintings, early to late   left: %s   right: %s'%(w,v,*out),flush=True)
