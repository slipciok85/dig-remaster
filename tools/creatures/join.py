"""everything that is new among the creatures into beastsnew.dat, and how they move into ways.dat"""
import pickle,struct,zlib,os
T='/home/claude/work/testdata/'; W='/home/claude/work/rodent/'
f=open(T+'beasts.dat','rb'); b=f.read(1032); had,=struct.unpack_from('<I',b,1028); P=[pickle.load(open(W+q,'rb')) for q in ('rodent.pkl','turtles.pkl','rest.pkl') if os.path.exists(W+q)]
arts=[]; poses=[]
for p in P:
    first=had+len(arts); arts+=p['arts']
    for c,w,h,x,y,fine,parts,key in p['poses']: poses.append(struct.pack('<6iI',c,w,h,x,y,3|fine<<8,len(parts))+b''.join(struct.pack('<i3f2i',first+a,ax,ay,1.,fl,0) for a,ax,ay,fl in parts)+struct.pack('<I',key)+bytes(80)+b'\0')
plain={k:v for p in P for k,v in p['plain'].items()}; m=b''.join(poses); z=zlib.compress(m,9)
o=b'DRS5'+b[4:1028]+struct.pack('<I',len(arts))+b''.join(arts)+struct.pack('<3I',len(poses),len(m),len(z))+z+struct.pack('<I',len(plain))+b''.join(struct.pack('<i',c)+v for c,v in sorted(plain.items())); open(T+'beastsnew.dat','wb').write(o); print('beastsnew.dat %.2f MB, %d paintings, %d pictures'%(len(o)/1e6,len(arts),len(poses)))
if not os.path.exists(W+'ways.before'): open(W+'ways.before','wb').write(open(T+'ways.dat','rb').read())
d=open(W+'ways.before','rb').read(); n,=struct.unpack_from('<i',d,4); E={}
for i in range(n): a,c,at,size=struct.unpack_from('<QQII',d,8+24*i); E[a,c]=d[at:at+size]
was=len(E); [E.update(p.get('ways',{})) for p in P]; K=sorted(E); head=b'DRV1'+struct.pack('<i',len(K)); at=len(head)+24*len(K); idx=b''
for k in K: idx+=struct.pack('<QQII',k[0],k[1],at,len(E[k])); at+=len(E[k])
open(T+'ways.dat','wb').write(head+idx+b''.join(E[k] for k in K)); print('ways.dat',was,'->',len(K),'%.2f MB'%(at/1e6))
