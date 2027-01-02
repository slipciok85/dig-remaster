"the module of the engine from python"
import ctypes,sys,numpy as np; sys.path.insert(0,'/home/claude/work/lips')
from base import *
L=ctypes.CDLL('/dev/shm/m/libmouth.so'); _f=ctypes.POINTER(ctypes.c_float); _b=ctypes.POINTER(ctypes.c_uint8)
L.mouth_paint.argtypes=[ctypes.c_int,ctypes.c_int,_f,ctypes.c_float,ctypes.c_float,ctypes.c_float]+[ctypes.c_int]*5+[_b]; assert L.mouth_open(b'/dev/shm/m/mouths.dat')
L.mouth_look.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,_f,ctypes.c_float,ctypes.c_float,ctypes.c_int]+[ctypes.c_int]*4+[_b]
def paint(c,a,x0,y0,person,sight,m,pose,gone=0.,lids=0,eyes=None,share=(1,1,1),more=(0,0)):
    "c, a: a drawing, straight colours and cover -> the same multiplied, with the mouth (number of a position, or None) and the eyes (lids -1: as drawn). m: the way to the face; or sight and m of three parts each: mouth, left eye, right eye"
    f=lambda m:np.ascontiguousarray(np.asarray(m,np.float32)[:2].reshape(-1)); d=np.ascontiguousarray(np.dstack([(c.astype(np.int32)*a[...,None]+127)//255,a]).astype(np.uint8)); h,w=a.shape
    if np.isscalar(sight): sight=[sight]*3; m=[m]*3
    for k in (1,2):
        if lids is not None and lids>=0 and m[k] is not None: L.mouth_look(person,int(sight[k]),k-1,f(m[k]).ctypes.data_as(_f),float(share[k]),float(more[0]),int(lids),int(x0),int(y0),w,h,d.ctypes.data_as(_b))
    if pose is not None and pose>=0 and m[0] is not None: L.mouth_paint(person,int(sight[0]),f(m[0]).ctypes.data_as(_f),float(share[0]),float(more[1]),float(gone),int(pose),int(x0),int(y0),w,h,d.ctypes.data_as(_b))
    return d
def crop(d,x0,y0,m,K=1,box=(0,0,FW,FH)):
    "the face of a multiplied drawing, K times as large"
    M=np.array([[m[0][0],m[0][1],m[0][2]+m[0][0]*x0+m[0][1]*y0],[m[1][0],m[1][1],m[1][2]+m[1][0]*x0+m[1][1]*y0],[0,0,1]]); S=np.array([[K,0,(K-1)/2-box[0]*K],[0,K,(K-1)/2-box[1]*K]],float); return cv2.warpAffine(d.astype(np.float32),(S@M).astype(np.float32),((box[2]-box[0])*K,(box[3]-box[1])*K),flags=cv2.INTER_CUBIC).clip(0,255)
