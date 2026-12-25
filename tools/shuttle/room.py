import struct,numpy as np,cv2
from cost import *; from frames import roompal,frame
from dump import strip,find
def room(rn):
    for k,x,y in ch(a0,b0):
        if k!='LFLF': continue
        for r0,r1 in find(x,y,'ROOM'):
            if loff.get(rn) not in (r0-8,x): continue
            h0,h1=find(r0,r1,'RMHD')[0]; H=D[h0:h1]; w,h=[(a,b) for a,b in (struct.unpack('<HH',H[4:8]),struct.unpack('<HH',H[:4])) if 100<b<=1000 and a>=300][0]
            i0,i1=find(r0,r1,'RMIM')[0]
            for kk,a,b in ch(i0,i1):
                s=find(a,b,'SMAP')
                if s:
                    p=s[0][0]; out=np.zeros((h,w+8),np.uint8); n=w//8; of=struct.unpack('<%dI'%n,D[p:p+4*n])
                    for j in range(n): strip(p-8+of[j],h,out,j*8,5)
                    return out[:,:w]
if __name__=='__main__':
    for r in (2,105):
        a=room(r); P=roompal(r); print(r,a.shape); cv2.imwrite(f'r{r}.png',P[a][...,::-1])
