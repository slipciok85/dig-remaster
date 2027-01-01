"""python3 actsheet.py out.jpg count clip clip ... : drawings of each clip with their numbers"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,key
def cells(clip,cols,k=.2):
    z=np.load('/home/claude/work/drawn/out/%s.npz'%clip); D=z['D']; n=len(D); I=np.unique(np.linspace(0,n-1,min(cols,n)).round().astype(int)); ys=np.nonzero((D[I][...,3].max(0)>8).any(1))[0]; y0,y1=ys.min(),ys.max()+1; T=[]
    for i in I:
        xs=np.nonzero((D[i][...,3]>8).any(0))[0]; o=key.on(D[i][y0:y1,xs.min():xs.max()+1].astype(np.float32),(96,82,80)); o=cv2.resize(o,None,fx=k,fy=k,interpolation=cv2.INTER_AREA).clip(0,255).astype(np.uint8)[...,::-1]; o=np.pad(o,((12,2),(4,max(2,26-o.shape[1])),(0,0)),constant_values=70); o=o.copy(); cv2.putText(o,str(i),(3,10),0,.34,(255,255,255),1); T.append(o)
    cv2.putText(T[0],clip.replace('act_',''),(3,22),0,.36,(120,220,255),1); return T
if __name__=='__main__':
    R=[]; W=1760
    for c in sys.argv[3:]:
        row=[]; w=0
        for t in cells(c,int(sys.argv[2])):
            if w+t.shape[1]>W: R.append(np.hstack(row)); row=[]; w=0
            row.append(t); w+=t.shape[1]
        R.append(np.hstack(row))
    cv2.imwrite(sys.argv[1],np.vstack([np.pad(r,((0,3),(0,W-r.shape[1]),(0,0))) for r in R]),[1,88]); print(sum(r.shape[0]+3 for r in R))
