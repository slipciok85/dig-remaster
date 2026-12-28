"everything the four recordings say about a step: the mean cycle of each, and where he starts, stops and turns"
from fbx import *
import sys,pickle
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d as gf
FPS=120
def load(f):
    t,J,x=skeleton(f,FPS); return t,J
def frame(J):
    up=np.array([0,1.,0]); s=J['LeftThigh']-J['RightThigh']; s=s*[1,0,1]; s/=np.linalg.norm(s,axis=1,keepdims=True); fw=gf(np.cross(s,up),FPS*.6,axis=0); fw/=np.linalg.norm(fw,axis=1,keepdims=True); return fw,np.cross(up,fw)
if __name__=='__main__':
    for f in ('01walkforward_walkspline','02-walkforward','04-running-out-of-frame','05-running-treadmill'):
        t,J=load(f'in/{f}.fbx'); n=len(J['Hips']); fw,rt=frame(J); h=J['Hips']; v=np.linalg.norm(np.gradient(gf(h,FPS*.15,axis=0),axis=0)[:,[0,2]],axis=1)*FPS; hd=np.degrees(np.unwrap(np.arctan2(fw[:,0],fw[:,2])))
        x=((J['RightFoot']-J['LeftFoot'])*fw).sum(1); print(f,'seconds',n/FPS,'joints',len(J)); 
        for a in range(0,n,FPS//2): print('  %.1fs speed %.0f heading %.0f feet %.0f hip %.1f'%(a/FPS,v[a],hd[a],x[a],h[a,1]),end=';')
        print()
    print(sorted(J))
