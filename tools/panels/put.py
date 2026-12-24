# puts the panels into icons.dat without painting everything else anew
import struct,zlib,numpy as np,make
f='/home/claude/src/scummvm/dists/engine-data/icons.dat'; d=open(f,'rb').read(); n,=struct.unpack('<i',d[4:8]); o=8; E=[]
for _ in range(n): i,w,h,l=struct.unpack('<4i',d[o:o+16]); E.append((i,d[o:o+16+l])); o+=16+l
E=[e for e in E if not 1400<=e[0]<1404]; t=0
for i,v in make.pictures().items(): z=v.astype(np.int16); z[:,1:]-=v[:,:-1]; c=zlib.compress((z&255).astype(np.uint8).transpose(2,0,1).tobytes(),9); t+=len(c); E.append((i,struct.pack('<4i',i,v.shape[1],v.shape[0],len(c))+c))
open(f,'wb').write(b'DICO'+struct.pack('<i',len(E))+b''.join(e[1] for e in E)); print(len(E),t//1024,'KB of panels')
