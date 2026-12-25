import struct,numpy as np,cv2,sys
from cost import *
def roompal(rn):
    for k,x,y in ch(a0,b0):
        if k!='LFLF': continue
        for r0,r1 in dump.find(x,y,'ROOM'):
            if loff.get(rn)==r0-8 or loff.get(rn)==x:
                for p0,p1 in dump.find(r0,r1,'PALS'):
                    for w0,w1 in dump.find(p0,p1,'WRAP'):
                        ap=dump.find(w0,w1,'APAL'); return np.frombuffer(D[ap[0][0]:ap[0][0]+768],np.uint8).reshape(256,3)
def frame(c,i):
    hd,pal,r,B=cels(c); w,h,X,Y,cd=r[i]; q=B['AKCD'][0]+cd; im=np.zeros((h,w),np.int32); codec=hd[4]
    if codec==5:
        for y in range(h):
            l=struct.unpack('<H',D[q:q+2])[0]; z=q+2; q=z+l; x=0
            while z<q and x<w:
                v=D[z]; z+=1; k=(v>>1)+1
                if v&1: im[y,x:x+k]=D[z]; z+=1
                else: im[y,x:x+k]=np.frombuffer(D[z:z+min(k,w-x)],np.uint8); z+=k
                x+=k
    return im
if __name__=='__main__':
    c=int(sys.argv[1]); P=roompal(int(sys.argv[2])); n=len(cels(c)[2]); print(n,[a[:4] for a in cels(c)[2]][::12]); T=[]
    for i in range(0,n,max(1,n//40)):
        im=frame(c,i); a=np.where(im[...,None]>0,P[im],np.uint8([40,70,40])).astype(np.uint8); b=np.zeros((130,176,3),np.uint8); b[:min(130,a.shape[0]),:min(176,a.shape[1])]=a[:130,:176]; cv2.putText(b,str(i),(120,122),0,.45,(255,255,0),1); T.append(b)
    while len(T)%8: T.append(np.zeros_like(T[0]))
    cv2.imwrite('/tmp/c%d.png'%c,np.vstack([np.hstack(T[k:k+8]) for k in range(0,len(T),8)])[...,::-1])
