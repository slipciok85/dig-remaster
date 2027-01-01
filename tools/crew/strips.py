"""strips.py recdir out.jpg first last [pictures in a row [width]] : a row for each recorded scene, to look through quickly"""
import sys,os,glob,pickle,cv2,numpy as np
def crop(q,W,H):
    k=H/200.; cx,cy=q['cam']; (x0,x1),(y0,y1)=q['x'],q['y']; mid=lambda x:W/2+(x-cx)*k; top=cy-100; a,b=mid(x0-48),mid(x1+48); u,w=(y0-92-top)*k,(y1+18-top)*k
    a,b,u,w=max(0,a),min(W,b),max(0,u),min(H,w)
    return int(a),int(max(b,a+100)),int(u),int(max(w,u+100))
def main(O,out,a,b,n=14,each=134):
    R=[]
    for f in sorted(glob.glob(O+'/*.pkl')):
        q=pickle.load(open(f,'rb'))
        if not a<=q['no']<=b: continue
        v=cv2.VideoCapture(f[:-4]+'.mp4'); T=[]
        while True:
            ok,p=v.read()
            if not ok: break
            T.append(p)
        if not T: print('none',f); continue
        H,W=T[0].shape[:2]; x0,x1,y0,y1=crop(q,W,H); w,h=x1-x0,y1-y0; k=min(each/w,170/h); m=max(1,int(n*each/(w*k+2))); m=min(m,2*n); rows=2 if len(T)>150 else 1; I=np.linspace(0,len(T)-1,m*rows).round().astype(int); c=[]
        for i in I: g=cv2.resize(T[i][y0:y1,x0:x1],(max(1,int(w*k)),max(1,int(h*k))),interpolation=cv2.INTER_AREA); cv2.putText(g,'%.1f'%(i/30),(2,g.shape[0]-3),0,.3,(0,255,255),1); c.append(np.pad(g,((0,1),(0,2),(0,0))))
        for r in range(rows):
            l=np.hstack(c[r*m:(r+1)*m]); 
            if r==0: l=np.pad(l,((13,0),(0,0),(0,0))).copy(); cv2.putText(l,'%d   %d_%d  room %d  %.1f s'%(q['no'],q['c'],q['a'],q['room'],q['D']),(2,10),0,.38,(255,255,255),1)
            R.append(l)
    if not R: print('nothing'); return
    w=max(r.shape[1] for r in R); cv2.imwrite(out,np.vstack([np.pad(r,((0,2),(0,w-r.shape[1]),(0,0))) for r in R]),[1,88]); print(out,len(R),w)
if __name__=='__main__': main(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),*[int(v) for v in sys.argv[5:]])
