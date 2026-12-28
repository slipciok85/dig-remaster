"runnew.dat: where the pictures of the run lie (from anew.py, kept as runraw.dat), and how far the frames of the new steps lie from the old ones"
import struct,pickle,glob
b=open('runraw.dat','rb').read(); n=struct.unpack_from('<i',b,4)[0]; R=[struct.unpack_from('<2i3f',b,8+20*i) for i in range(n)]; S={}
for f in ('low','brink','mag'):
    try: S.update(pickle.load(open(f'shifts_{f}.pkl','rb')))
    except FileNotFoundError: print('no',f)
o=[(w,a,x-S[w][0],y-S[w][1],m-S[w][2]) if w in S else (w,a,x,y,m) for w,a,x,y,m in R if w!=a]+[(a,a,float(x),float(y),float(m)) for a,(x,y,m) in sorted(S.items())]
T='/home/claude/work/testdata/runnew.dat'; open(T,'wb').write(b'DRR1'+struct.pack('<i',len(o))+b''.join(struct.pack('<2i3f',*r) for r in o)); print(len(R),len(o),'largest shift',max(max(abs(v) for v in s) for s in S.values()))
