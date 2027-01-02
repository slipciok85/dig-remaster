"""python3 pack.py out.dat [faces.pkl] : mouths.pkl, the places in the faces and where the face of everybody is in the drawings -> mouths.dat"""
import pickle,struct,sys,numpy as np,table
from blank import PLAIN
from eyes import BOX
PEOPLE=['low','brink','maggie','lowsuit','brinksuit','maggiesuit']
def head():
    P=pickle.load(open('mouths.pkl','rb')); E=pickle.load(open('eyes.pkl','rb')); o=[b'DRMO',struct.pack('<I',1)]
    for n in PEOPLE:
        for s,v in enumerate(('front','slant','side')):
            q=table.FACES[n,v]; h=lambda L,k:(np.array([(x-.5,y-.5) for x,y in L]+[(0,0)]*(k-len(L)),np.float32)).reshape(-1); T,ok=P[n,v,'tone']; T=np.where(np.array(ok)[:,None],T,0).astype(np.float32); hx,hy=q['hinge']; hinge=np.float32((hx-.5,hy-.5) if hx else (0,0)); edge=[(x,y) for x,y in PLAIN[n]] if s==2 else q['edge'] if s==1 else []
            f=np.concatenate([h(q['line'],4),h(q['chin'],6),hinge,np.float32([q['neck'],q['wider'],q['above'],q['below']]),h(q['skin'],6),T.reshape(-1),h(edge,9)]); assert len(f)==74,len(f); o.append(f.astype('<f4').tobytes())
            for i in range(5): x,y,px=P[n,v,i]; o.append(struct.pack('<4h',x,y,px.shape[1],px.shape[0])+px.tobytes())
            e=E[n,v]; B=BOX[n,v]; I=sorted(range(len(B)),key=lambda i:B[i][0]); I=[None]*(2-len(B))+I; cut=None if len(B)<2 else int(round((B[I[0]][2]+B[I[1]][0])/2))
            for k,i in enumerate(I): # the left one and the right one by themselves
                if i is None: o.append(np.zeros(30,'<f4').tobytes()+struct.pack('<4h',0,0,0,0)*3); continue
                A=np.float32(e['skin']); C=np.float32(e['tone']); z=np.zeros((6,2),np.float32); c=np.zeros((6,3),np.float32)
                if len(B)==2: z[:3]=A[3*i:3*i+3]; c[:3]=C[3*i:3*i+3]
                else: z[:]=A; c[:]=C
                o.append(z.astype('<f4').tobytes()+c.astype('<f4').tobytes()); a,b=(0,(cut-e['x'])*2) if cut and k==0 else ((cut-e['x'])*2,None) if cut else (0,None)
                for px in e['px']: q=px[:,a:b]; o.append(struct.pack('<4h',e['x']+a//2,e['y'],q.shape[1],q.shape[0])+q.tobytes())
    return b''.join(o)
if __name__=='__main__':
    b=head(); F=pickle.load(open(sys.argv[2],'rb')) if len(sys.argv)>2 else []
    b+=struct.pack('<I',len(F))
    for f in F:
        b+=struct.pack('<4H4h',f['id'],f['n'],f['w'],f['h'],f['x0'],f['y0'],*[int(v) for v in f['calm']])
        at=len(b)
        for j in range(f['n']): b+=np.asarray(f['m'][j],'<f4').reshape(-1).tobytes()+bytes([int(v) for v in [*f['sight'][j],*f['share'][j]]])+bytes([int(f['quiet'][j]),int(np.clip(round(f['gone'][j]*16),0,255)),int(f['lids'][j]),int(f['more'][j][0]),int(f['more'][j][1]),0]) # m: 3 ways of 2 x 3
        assert len(b)==at+84*f['n'],f['id']
    open(sys.argv[1],'wb').write(b); print(sys.argv[1],len(b),len(F),'takes')
