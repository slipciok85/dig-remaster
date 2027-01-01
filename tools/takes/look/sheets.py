"sheets.py recdir out.jpg no,no,... [cells in a row] [width]: pictures of several scenes, a row or more for each, only the part that was painted"
import sys,glob,pickle,cv2,numpy as np
sys.path.insert(0,'/home/claude/work/anim'); import importlib.util as u; s=u.spec_from_file_location('p','/home/claude/work/anim/parts.py'); P=u.module_from_spec(s); s.loader.exec_module(P)
O,out=sys.argv[1:3]; N=[int(n) for n in sys.argv[3].split(',')]; cols=int(sys.argv[4]) if len(sys.argv)>4 else 14; w=int(sys.argv[5]) if len(sys.argv)>5 else 184; R=[]
for no in N:
    g=sorted(glob.glob(O+'/%03d_*.pkl'%no))
    if not g: print('no',no); continue
    q=pickle.load(open(g[0],'rb')); v=cv2.VideoCapture(g[0][:-4]+'.mp4'); F=[]
    while True:
        ok,p=v.read()
        if not ok: break
        F.append(p)
    if not F: print('empty',no); continue
    x,y,n,h=P.region(q,F[0].shape[1],F[0].shape[0]); rows=max(1,min(3,int(np.ceil(len(F)/90)))); k=cols*rows; I=[int(i) for i in np.linspace(0,len(F)-1,k)]; T=[]
    for i in I:
        t=cv2.resize(F[i][y:y+h,x:x+n],(w,int(w*9/16)),interpolation=cv2.INTER_AREA); cv2.putText(t,'%d'%i,(2,11),0,.36,(0,255,255),1); T.append(t)
    cv2.putText(T[0],'%d: %d_%d'%(no,q['c'],q['a']),(2,int(w*9/16)-5),0,.42,(0,255,0),1)
    R+=[np.hstack(T[r*cols:(r+1)*cols]) for r in range(rows)]+[np.full((3,w*cols,3),255,np.uint8)]
cv2.imwrite(out,np.vstack(R),[1,88]); print(np.vstack(R).shape)
