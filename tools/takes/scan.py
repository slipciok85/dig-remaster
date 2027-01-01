"""scan.py recdir out.json : looks for single wrong pictures, leaps and pictures that stand still in every recorded scene
   scan.py sheet recdir outprefix first last : every scene as a row of pictures, close to the people"""
import sys,os,glob,pickle,json,cv2,numpy as np
sys.path.insert(0,'/home/claude/work/anim'); from parts import region
def frames(f):
    v=cv2.VideoCapture(f); F=[]
    while True:
        ok,p=v.read()
        if not ok: return F
        F.append(p)
def scan(f):
    q=pickle.load(open(f[:-4]+'.pkl','rb')); F=frames(f)[2:]
    if len(F)<4: return dict(no=q['no'],n=len(F))
    H,W=F[0].shape[:2]; x,y,n,h=region(q,W,H); G=[p[y:y+h,x:x+n].astype(np.int16) for p in F]; D=[np.abs(G[k]-G[k-1]).mean(2).astype(np.float32) for k in range(1,len(G))]
    still=[float(np.percentile(cv2.blur(d,(9,9)),99)) for d in D]; out=[]
    for k in range(1,len(G)-1):
        c=np.abs(G[k+1]-G[k-1]).mean(2).astype(np.float32); g=cv2.blur(np.minimum(D[k-1],D[k])-c,(7,7)); w=g>24; A=int(w.sum()); j=np.nonzero(w); out.append((A,k+2,int(j[1].mean())+x if A else 0,int(j[0].mean())+y if A else 0))
    usual=float(np.median([o[0] for o in out])) if out else 0; out=sorted(((round(A/(usual+150),1),A,k,i,j) for A,k,i,j in out),reverse=True)
    lp=[int((cv2.blur(d,(7,7))>24).sum()) for d in D]; m=float(np.median(lp)); L=sorted([(round(v/(m+300),1),v,k+3) for k,v in enumerate(lp)],reverse=True)[:4]
    dup=[k+3 for k in range(1,len(still)-1) if still[k]<.12*min(still[k-1],still[k+1]) and min(still[k-1],still[k+1])>3]
    return dict(no=q['no'],c='%d_%d'%(q['c'],q['a']),room=q['room'],n=len(F)+2,wrong=out[:4],leaps=L,usual=round(m,1),dup=dup)
def box(q,W,H):
    k=H/200.; cx,cy=q['cam']; (x0,x1),(y0,y1)=q['x'],q['y']; l,r,t,d=q.get('ext') or (x0-25,x1+25,y0-85,y1+6); X=lambda x:W/2+(x-cx)*k; Y=lambda y:(y-(cy-100))*k
    a,b,c,e=X(min(l,x0-16)-7),X(max(r,x1+16)+7),Y(min(t,y0-20)-6),Y(max(d,y1+2)+7); return [int(v) for v in (max(0,a),max(0,c),min(W,b),min(H,e))]
def sheet(O,out,a,b,wide=1880,high=1500,least=14):
    R=[]; n=0
    def put():
        nonlocal R,n
        if not R: return
        w=max(r.shape[1] for r in R); I=np.vstack([cv2.copyMakeBorder(r,0,4,0,w-r.shape[1],cv2.BORDER_CONSTANT) for r in R]); cv2.imwrite('%s%02d.jpg'%(out,n),I,[1,88]); print('%s%02d.jpg'%(out,n),I.shape); R=[]; n+=1
    for f in sorted(glob.glob(O+'/*.pkl')):
        q=pickle.load(open(f,'rb'))
        if not a<=q['no']<=b: continue
        F=frames(f[:-4]+'.mp4')[2:]
        if not F: continue
        H,W=F[0].shape[:2]; x0,y0,x1,y1=box(q,W,H); w,h=x1-x0,y1-y0; s=min(1.25,250/h,wide/3/w); per=int(wide//(w*s+3)); rows=1 if per>=least else min(3,-(-least//per)); k=per*rows
        I=[int(round(i)) for i in np.linspace(0,len(F)-1,k)]; T=[]
        for i in I:
            t=cv2.resize(F[i][y0:y1,x0:x1],None,fx=s,fy=s,interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC); cv2.putText(t,'%d'%(i+2),(2,11),0,.38,(0,255,255),1); T.append(cv2.copyMakeBorder(t,0,0,0,3,cv2.BORDER_CONSTANT))
        for r in range(rows):
            row=np.hstack(T[r*per:(r+1)*per])
            if r==0: cv2.putText(row,'%d: %d_%d room %d'%(q['no'],q['c'],q['a'],q['room']),(4,row.shape[0]-6),0,.5,(255,255,255),1)
            if sum(t.shape[0]+4 for t in R)+row.shape[0]>high: put()
            R.append(row)
    put()
if __name__=='__main__':
    if sys.argv[1]=='sheet': sheet(sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
    else:
        O=sys.argv[1]; J=json.load(open(sys.argv[2])) if os.path.exists(sys.argv[2]) else {}
        for f in sorted(glob.glob(O+'/*.pkl')):
            m=f[:-4]+'.mp4'; key=os.path.basename(f)[:-4]
            if key in J and J[key].get('t')==os.path.getmtime(m): continue
            J[key]=dict(scan(m),t=os.path.getmtime(m)); json.dump(J,open(sys.argv[2],'w')); q=J[key]
            print(q['no'],q.get('c'),'wrong',q.get('wrong',[])[:2],'leaps',q.get('leaps',[])[:2],'usual',q.get('usual'),'still',len(q.get('dup',[])),flush=True)
