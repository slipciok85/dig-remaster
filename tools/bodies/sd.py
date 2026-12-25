"read and write suits.dat"
import struct,zlib,numpy as np
def load(p='/home/claude/src/scummvm/dists/engine-data/suits.dat'):
    D=open(p,'rb').read(); assert D[:4]==b'DRS4'; o=4; head=D[4:4+1024]; o=4+1024; n,=struct.unpack_from('<I',D,o); o+=4; A=[]
    for _ in range(n):
        w,h,s,z=struct.unpack_from('<4I',D,o); o+=16; A.append(dict(w=w,h=h,s=s,z=D[o:o+z])); o+=z
    cnt,whole,packed=struct.unpack_from('<3I',D,o); o+=12; M=zlib.decompress(D[o:o+packed]); assert len(M)==whole; o+=packed; tail=D[o:]
    P=[]; q=0
    for _ in range(cnt):
        a=list(struct.unpack_from('<7i',M,q)); q+=28; parts=[]
        for _ in range(a[6]): parts.append(list(struct.unpack_from('<i3f2i',M,q))); q+=24
        key,=struct.unpack_from('<I',M,q); q+=4; look=M[q:q+80]; q+=80; f=M[q]; q+=1; rest=b''
        if f: k=(a[1]*a[2]+7)//8; rest=M[q:q+k]; q+=k
        P.append(dict(costume=a[0],w=a[1],h=a[2],x=a[3],y=a[4],kind=a[5],parts=parts,key=key,look=look,rest=rest))
    assert q==len(M),(q,len(M)); return head,A,P,tail
def pic(a):
    n=a['s']&15; c=a['w']*a['h']; pl=np.frombuffer(zlib.decompress(a['z']),np.uint8).reshape(n,4,a['h'],a['w']); out=np.zeros((n,a['h'],a['w'],4),np.uint8)
    out[0]=np.cumsum(pl[0],axis=2,dtype=np.uint8).transpose(1,2,0)
    for s in range(1,n): out[s]=out[0]+pl[s].transpose(1,2,0)
    return out
def pack(px):
    n,h,w,_=px.shape; pl=np.zeros((n,4,h,w),np.uint8); q=px.transpose(0,3,1,2); pl[0]=q[0]; pl[0][:,:,1:]=q[0][:,:,1:]-q[0][:,:,:-1]
    for s in range(1,n): pl[s]=q[s]-q[0]
    return zlib.compress(pl.tobytes(),9)
def save(p,head,A,P,tail):
    b=[b'DRS4',head,struct.pack('<I',len(A))]
    for a in A: b+=[struct.pack('<4I',a['w'],a['h'],a['s'],len(a['z'])),a['z']]
    m=b''.join(struct.pack('<7i',x['costume'],x['w'],x['h'],x['x'],x['y'],x['kind'],len(x['parts']))+b''.join(struct.pack('<i3f2i',*t) for t in x['parts'])+struct.pack('<I',x['key'])+x['look']+(b'\1'+x['rest'] if x['rest'] else b'\0') for x in P)
    z=zlib.compress(m,9); b+=[struct.pack('<3I',len(P),len(m),len(z)),z,tail]; open(p,'wb').write(b''.join(b))
