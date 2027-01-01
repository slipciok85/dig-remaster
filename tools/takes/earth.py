"""the digging as a movement that goes round: one load of earth, from the blade above the ground to the blade above the ground -> act_low_slant35.3, act_brink_slant38.3
python3 earth.py low|brink"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2,mid
D_='/home/claude/work/drawn/out/act_'
def small(q): return cv2.resize(q.astype(np.float32)*(q[...,3:]/255.),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
def round_(src,dst,I,mids=2):
    "drawings I in their order, and as many between the last one and the first one"
    z=np.load(D_+src+'.npz'); D,J=z['D'],z['J']; E=[D[i] for i in I]; K=[J[i] for i in I]; s=lambda x:x*x*(3-2*x); X=[(k+1)/(mids+1) for k in range(mids)]
    E+=list(mid.between([(D[I[-1]],D[I[0]],float(x)) for x in X],1)) if X else []; K+=[J[I[-1]]*(1-x)+J[I[0]]*x for x in X]; np.savez_compressed(D_+dst+'.npz',D=np.stack(E),J=np.stack(K).astype(np.float32),t=np.arange(len(E),dtype=float),box=z['box']); print(dst,len(E),'drawings')
def seam(src,A,B):
    "which two drawings are most alike"
    D=np.load(D_+src+'.npz')['D']; S={i:small(D[i]) for i in {*A,*B}}; L=sorted((float(np.abs(S[a]-S[b]).mean()),a,b) for a in A for b in B); return L[:6]
if __name__=='__main__':
    if 'low' in sys.argv: print(seam('low_slant35.0',range(52,62),range(33,40))); round_('low_slant35.0','low_slant35.3',list(range(56,33,-1)),0)
    if 'brink' in sys.argv: print(seam('brink_slant38.0',range(0,10),range(22,34))); round_('brink_slant38.0','brink_slant38.3',list(range(9,33)),0)
