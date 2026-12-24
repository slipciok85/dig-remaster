import sys,types; sys.path[:0]=['/home/claude/work/wide','/home/claude/work/depth']; sys.modules.setdefault("try2",types.ModuleType("try2"))
import numpy as np,pickle,cv2,paint as p
D=p.rooms(); C=pickle.load(open('maps.pkl','rb')); O=[]
hi=lambda a:np.abs(a-cv2.GaussianBlur(a,(0,0),2.5))
for k,(w,l,r) in sorted(C.items()):
    if k not in D or k in(78,1079): continue
    pal,ix=D[k]
    if ix.shape[1]!=w: continue
    for n,c,f in(('L',l[:,::-1],ix[:,::-1]),('R',r,ix)):
        try: a=pal[c].astype(np.float32); b=pal[f[:,-66:-2]].astype(np.float32)
        except Exception as e: print(k,n,e); continue
        O.append((hi(a)[:,10:].mean()/(hi(b).mean()+.6),k,n,hi(b).mean()))
for o in sorted(O)[:26]: print('%.2f %d%s %.1f'%o)
