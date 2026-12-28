# pairs of pictures that follow one another, of everything that is drawn as a figure of its own and is no painted person
import sys,hashlib,collections,pickle
from graph import *
import exact
CRE=[54,101,128,129,130,131,132,133,134,135,136,139,160,179,180,182,183,184,202,205,206,218,239,257,258,259,303,321,325,108,109,110,111,112,113]
def key(q): return hashlib.md5(np.array([q[0].shape[1],q[0].shape[0],q[2],q[3]],np.int32).tobytes()+np.where(q[1],q[0],0).astype(np.uint8).tobytes()+q[1].tobytes()).hexdigest()
def pairs(ids):
    C=load(); O={}; pic={}
    for t,o,n in blocks(I,0,len(I)):
        if t=='DCOS': num=struct.unpack_from('<H',I,o+8)[0]; rooms=I[o+10:o+10+num]
    for i in ids:
        c=C[i]; seen=set(); L=[]
        for a in range(c.chores):
            for l in c.chore(a):
                try: f,E=reach(c,l)
                except Exception: continue
                memo={}
                for p in E:
                    s=c.shown(p,c.step(p)); q=exact.body(c,s) if s else None
                    if q is not None and q[1].sum()>=24 and q[1].size<=48000: memo[p]=(key(q),q); pic.setdefault((i,memo[p][0]),q)
                for p in E:
                    for n in E[p]:
                        if p in memo and n in memo and memo[p][0]!=memo[n][0] and (memo[p][0],memo[n][0]) not in seen: seen.add((memo[p][0],memo[n][0])); L.append((memo[p][0],memo[n][0]))
        O[i]=L
    return O,pic,{i:rooms[i] for i in ids}
if __name__=='__main__':
    O,pic,rooms=pairs(CRE); print(sum(map(len,O.values())),len(pic)); print({k:len(v) for k,v in O.items()}); pickle.dump((O,pic,rooms),open('/home/claude/work/side/ways.pkl','wb'))
