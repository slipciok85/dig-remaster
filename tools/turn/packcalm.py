"the chosen ways into ways.dat: packcalm.py out.dat"
from sim import *
R={}
for f in glob.glob('/tmp/calm[0-9].pkl')+glob.glob('/tmp/calmg[0-9].pkl'): R.update(pickle.load(open(f,'rb')))
E={}; out=0
for f,(k,m,l,_) in R.items():
    z=np.load(f); on=z['on']
    if on.sum()==0: continue
    if k=='as it was':
        q,e=z['q'],z['e']; d=(e>46)&on
        if d.sum()/on.sum()>.30: out+=1; continue
        d=cv2.dilate(d.astype(np.uint8),np.ones((3,3),np.uint8))
    else: q=np.clip((m*4).round(),-127,127).astype(np.int8); d=l.astype(np.uint8)
    gh,gw=on.shape
    if gw>255 or gh>255: out+=1; continue
    p=np.stack([q[...,0],q[...,1],d.astype(np.int8)]); x=np.diff(p,axis=2,prepend=0); x[:,1:,0]=p[:,1:,0]-p[:,:-1,0]
    E[int(z['a']),int(z['b'])]=struct.pack('<hhBB',int(z['ox']),int(z['oy']),gw,gh)+zlib.compress(x.astype(np.int8).tobytes(),9)
K=sorted(E); head=b'DRV1'+struct.pack('<i',len(K)); at=len(head)+24*len(K); idx=b''
for k in K: idx+=struct.pack('<QQII',k[0],k[1],at,len(E[k])); at+=len(E[k])
open(sys.argv[1],'wb').write(head+idx+b''.join(E[k] for k in K)); print(len(K),'ways',out,'left out',at//1024,'KB')
