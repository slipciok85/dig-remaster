"""drawings that are softer or coarser than those beside them: python3 soft.py out.pkl [pattern ...]: how sharp the lines of every packed drawing are
python3 soft.py list in.pkl [least]"""
import sys,os,glob,pickle,subprocess,numpy as np,cv2
AV='/home/claude/work/drawn/av1/'
def both(f):
    z=np.load(f[:-4]+'.npz'); w,h=[int(v) for v in z['box'][2:]]; p=subprocess.Popen(['ffmpeg','-v','error','-threads','1','-i',f,'-f','rawvideo','-pix_fmt','gray','-'],stdout=subprocess.PIPE)
    while True:
        b=p.stdout.read(w*h*2)
        if len(b)<w*h*2: break
        q=np.frombuffer(b,np.uint8).reshape(2*h,w); yield q[:h],q[h:]
    p.wait()
def sharp(y,a):
    "how thin the lines are: what is left of the strongest edges after a slight blur"
    m=cv2.erode((a>200).astype(np.uint8),np.ones((9,9),np.uint8))>0
    if m.sum()<400: return 0.
    y=y.astype(np.float32); g=np.abs(y-cv2.GaussianBlur(y,(0,0),1.2)); f=np.abs(cv2.GaussianBlur(y,(0,0),1.2)-cv2.GaussianBlur(y,(0,0),3.)); v=f[m]; t=np.partition(v,-max(50,int(v.size*.03)))[-max(50,int(v.size*.03))]; k=m&(f>=t); return float(g[k].mean()/max(f[k].mean(),1e-3))
if __name__=='__main__' and sys.argv[1]!='list':
    f_=sys.argv[1]; R=pickle.load(open(f_,'rb')) if os.path.exists(f_) else {}
    for f in sorted(glob.glob(AV+'*.ivf')):
        n=os.path.basename(f)[:-4]
        if not os.path.exists(f[:-4]+'.npz') or '.torn' in n or n.startswith(('things','stump.')) or (sys.argv[2:] and not any(p in n for p in sys.argv[2:])): continue
        t=os.path.getmtime(f)
        if n in R and R[n][0]==t: continue
        R[n]=(t,np.array([sharp(y,a) for y,a in both(f)])); pickle.dump(R,open(f_,'wb'))
if __name__=='__main__' and sys.argv[1]=='list':
    R=pickle.load(open(sys.argv[2],'rb')); L=[]; least=float(sys.argv[3]) if len(sys.argv)>3 else .15
    for n,(_,r) in R.items():
        k=len(r)
        for i in range(k):
            I=[j for j in (i-3,i-2,i-1,i+1,i+2,i+3) if 0<=j<k]
            if I and r[i]>0: d=1-float(r[i]/max(np.median(r[I]),1e-3)); L.append((d,float(r[i]),n,i))
    L.sort(reverse=True); L=[q for q in L if q[0]>least]; print(len(L),'of',sum(len(r) for _,r in R.values())); print('\n'.join('%.2f %.2f %s %d'%q for q in L[:200]))
