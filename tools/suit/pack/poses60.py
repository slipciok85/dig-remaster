# the last nine pictures of an astronaut that were still shown as old paintings go over to the films with the new pack
import struct,zlib,sys
D='/dev/shm/g/DigRemaster-linux/data/suits.dat'; b=open(D,'rb').read(); o=4+768+256; n,=struct.unpack_from('<I',b,o); o+=4
for _ in range(n): w,h,s_,z=struct.unpack_from('<4I',b,o); o+=16+z
c,wh,pk=struct.unpack_from('<3I',b,o); m=bytearray(zlib.decompress(b[o+12:o+12+pk])); rest=b[o+12+pk:]; print('poses',c,'packed',pk,'of',len(m),wh,'after',len(rest)); d=0; done=[]
NEW={26:(3617,-18.0,-46.8,.74),27:(3640,-17.4,-44.4,.74),3:(3649,-18.5,-61.4,1.0)}
src={}
for i in range(c):
    co,w,h,x,y,k,parts=struct.unpack_from('<6iI',m,d); at=d; d+=28; L=[struct.unpack_from('<i3f2i',m,d+24*j) for j in range(parts)]; p0=d; d+=24*parts+4+80; r=m[d]; d+=1
    if r: d+=(w*h+7)//8
    if co==8 and k&255==2 and parts==1: src.setdefault(L[0][0],L[0])
    if co==1 and k&255==2 and parts==1: src.setdefault(L[0][0],L[0])
    if (co==8 or co==1) and k&255==0 and parts==1 and L[0][0] in NEW and not(co==1 and L[0][0]!=3): done.append((i,at,p0,k,L[0],bool(r),(x,y,w,h)))
for i,at,p0,k,q,r,box in done:
    t=NEW[q[0]][0]; s=src[t]; struct.pack_into('<i',m,at+20,(k&~255)|2); struct.pack_into('<i3f2i',m,p0,*s); print(i,box,'rest' if r else '',q[0],'->',s)
z=zlib.compress(bytes(m),9); new=b[:o]+struct.pack('<3I',c,wh,len(z))+z+rest; open('/dev/shm/t/suits_new.dat','wb').write(new); print(len(b),len(new))
