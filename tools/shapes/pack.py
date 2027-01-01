"""python3 mkshapes.py /tmp/shapes out: the raw shapes that the test build wrote (SHAPES=/tmp/shapes) as shapes.dat"""
import struct,sys,zlib,numpy as np
src,out=sys.argv[1:3]; table=[]; blobs=[]; at=0
for beasts in (0,1):
    d=open('%s.%d'%(src,beasts),'rb').read(); a=0; of={}
    while True:
        c,=struct.unpack_from('<i',d,a)
        if c==-1: poses=struct.unpack_from('<i',d,a+4)[0]; break
        c,key,x,y,w,h=struct.unpack_from('<iIiiii',d,a); a+=24; q=np.frombuffer(d,np.uint8,w*h*4,a).reshape(h,w,4).astype(int); a+=w*h*4
        # as fine as the game needs it for light and masks: sixteen steps of a colour, eight of how much is there
        q=np.dstack([np.minimum(255,(q[...,:3]+8)//16*16),np.minimum(255,(q[...,3:]+16)//32*32)]).astype(np.uint8); q[q[...,3]==0]=0; on=q[...,3]>0
        if on.any(): ys,xs=np.nonzero(on); x+=int(xs.min()); y+=int(ys.min()); q=q[ys.min():ys.max()+1,xs.min():xs.max()+1]
        else: q=q[:0,:0]
        h,w=q.shape[:2]; q=q.reshape(-1,4)
        z=zlib.compress(np.diff(q.T.astype(np.uint8),axis=1,prepend=0).astype(np.uint8).tobytes(),9) if w*h else b''; of.setdefault(c,[]).append((key,x,y,w,h,z))
    for c in sorted(of):
        L=of[c]; head=struct.pack('<I',len(L)); body=b''
        for key,x,y,w,h,z in L: head+=struct.pack('<IhhHHII',key,x,y,w,h,len(body),len(z)); body+=z
        blobs.append(head+body); table.append((beasts,poses,c,len(head)+len(body)))
    print('beasts' if beasts else 'people',poses,'poses',len(of),'costumes',sum(map(len,of.values())),'shapes')
o=8+20*len(table); f=open(out,'wb'); f.write(b'DSH2'+struct.pack('<I',len(table)))
for b,p,c,z in table: f.write(struct.pack('<IIiII',b,p,c,o,z)); o+=z
for b in blobs: f.write(b)
f.close(); print('%.2f MB'%(o/1e6))
