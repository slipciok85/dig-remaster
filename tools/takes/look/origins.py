"costume -> where the scripts put the actor that wears it: room, x, y, and which movements are started"
import re,glob,os,collections,pickle
W=collections.defaultdict(collections.Counter); AN=collections.defaultdict(collections.Counter)
for f in sorted(glob.glob('/home/claude/work/scr/*.txt')):
    room=int(os.path.basename(f)[:3]); cur=None; has={}; at={}
    for l in open(f,errors='replace'):
        m=re.search(r'setCurActor\((-?\d+)\)',l)
        if m: cur=int(m.group(1))
        m=re.search(r'setCostume\((\d+)\)',l)
        if m and cur is not None:
            c=int(m.group(1)); has[cur]=c
            if cur in at and at[cur][1]>0: W[c][(room,)+at[cur][0]]+=1; at[cur]=(at[cur][0],at[cur][1]-1)
        m=re.search(r'putActor(?:InXY|InRoom|XY)?\((\d+),(-?\d+),(-?\d+),(-?\d+)\)',l) or re.search(r'putActor(?:InXY|InRoom|XY)?\((\d+),(-?\d+),(-?\d+)\)',l)
        if m:
            a,x,y=[int(v) for v in m.groups()[:3]]; at[a]=((x,y),1)
            if a in has: W[has[a]][(room,x,y)]+=1
        m=re.search(r'animateActor\((\d+),(\d+)\)',l)
        if m:
            a,n=int(m.group(1)),int(m.group(2))
            if a in has and n<200: AN[has[a]][(room,n)]+=1
pickle.dump((dict(W),dict(AN)),open('/tmp/origins.pkl','wb'))
import sys
I=[int(v) for v in sys.argv[1:]] or sorted(W)
for c in I: print(c,[(k,v) for k,v in W[c].most_common(5)],'anims',sorted({n for (r,n) in AN[c]}))
