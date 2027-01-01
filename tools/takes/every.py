"""every.py out.jpg high cols name.take[:step[:from:to]] ...: all drawings of a movement as they are packed (av1/), each on the same place of the ground; a line under the soles. To look through all of them by eye"""
import sys,os,subprocess,numpy as np,cv2
AV='/home/claude/work/drawn/av1/'
def drawings(name):
    z=np.load(AV+name+'.npz'); x0,y0,w,h=[int(v) for v in z['box']]; p=subprocess.Popen(['ffmpeg','-v','error','-threads','1','-i',AV+name+'.ivf','-f','rawvideo','-pix_fmt','yuv444p','-'],stdout=subprocess.PIPE); C=[]; M=[]
    while True:
        b=p.stdout.read(w*h*6)
        if len(b)<w*h*6: break
        q=np.frombuffer(b,np.uint8).reshape(3,2*h,w); y,u,v=q[0,:h].astype(np.float32),q[1,:h].astype(np.float32)-128,q[2,:h].astype(np.float32)-128; R=y+1.5748*v; B=y+1.8556*u; G=(y-.2126*R-.0722*B)/.7152; C.append(np.stack([R,G,B],-1).clip(0,255).astype(np.uint8)); M.append(q[0,h:].copy())
    p.wait(); return np.stack(C),np.stack(M),(x0,y0),z
def sheet(out,H,cols,names,wide=2000):
    rows=[]
    for q in names:
        n,*r=q.split(':'); C,A,(x0,y0),z=drawings(n); st=int(r[0]) if r else 1; a=int(r[1]) if len(r)>1 else 0; b=int(r[2]) if len(r)>2 else len(C); J=z['J'] if 'J' in z.files else None; h,w=A.shape[1:]; S=H/h if H>0 else -H/100.; m=(A[a:b:st]>60).any(0); xs=np.nonzero(m.any(0))[0]; ys=np.nonzero(m.any(1))[0]; u0,u1,v0,v1=max(0,xs[0]-3),xs[-1]+4,max(0,ys[0]-3),ys[-1]+4; p0,p1=[float(q) for q in os.environ.get('PART','0:1').split(':')]; v0,v1=int(v0+(v1-v0)*p0),int(v0+(v1-v0)*p1); S=H/(v1-v0) if H>0 else S; cells=[]
        for i in range(a,min(b,len(C)),st):
            al=A[i,v0:v1,u0:u1,None].astype(np.float32)/255; g=(C[i,v0:v1,u0:u1]*al+np.array([98,84,92])*(1-al)).clip(0,255).astype(np.uint8)[...,::-1]; g=cv2.resize(g,None,fx=S,fy=S,interpolation=cv2.INTER_AREA if S<1 else cv2.INTER_CUBIC); cv2.putText(g,str(i),(1,10),0,.34,(0,255,255),1); cells.append(np.pad(g,((0,1),(0,1),(0,0))))
        per=cols or max(1,wide//cells[0].shape[1])
        while len(cells)%per: cells.append(np.zeros_like(cells[0]))
        lab=np.zeros((14,cells[0].shape[1]*per,3),np.uint8); cv2.putText(lab,'%s  %d drawings'%(n,len(C)),(3,11),0,.42,(255,255,255),1); rows.append(np.vstack([lab]+[np.hstack(cells[i:i+per]) for i in range(0,len(cells),per)]))
    w=max(r.shape[1] for r in rows); s=np.vstack([np.pad(r,((0,0),(0,w-r.shape[1]),(0,0))) for r in rows]); cv2.imwrite(out,s,[1,88]); return s.shape
if __name__=='__main__': print(sheet(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4:]))
