"""which animations of a figure the scripts of the game really play: python3 scripts.py -> match/seq/anims.pkl: costume -> {anims}, and the order in which one script plays them"""
import re,glob,os,collections,pickle
S='/home/claude/work/scripts/'
def parse():
    A=collections.defaultdict(set); O=collections.defaultdict(list); loose=[]; room=collections.defaultdict(set)
    for f in sorted(glob.glob(S+'*.txt')):
        n=os.path.basename(f)[:-4]; m=re.match(r'g(\d+)_r(\d+)$|r(\d+)_',n); r=int(m.group(2) or m.group(3)) if m else 0; cur=None; cos={}; run={}
        for l in open(f,encoding='latin1'):
            q=re.search(r'actorOps\.setCurActor\((.*?)\)',l)
            if q: cur=q.group(1)
            q=re.search(r'actorOps\.setCostume\((.*?)\)',l)
            if q:
                c=q.group(1)
                if cur in run and run[cur][1]: O[run[cur][0]].append((n,run[cur][1]))
                if c.isdigit(): cos[cur]=int(c); run[cur]=(int(c),[]); room[r,cur].add(int(c)); A[int(c)]|=set()
                else: cos.pop(cur,None); run.pop(cur,None)
            q=re.search(r'animateActor\((.*?),(.*)\)\s*$',l.strip())
            if q:
                a,v=q.groups()
                if not v.isdigit(): v=re.findall(r'\d+',v) if '[' not in v else []; v=[int(x) for x in v if int(x)<200]
                else: v=[int(v)]
                for x in v:
                    if a in cos:
                        run[a][1].append(x)
                        if x<1000: A[cos[a]].add(x)
                    else: loose.append((r,a,x,n))
            q=re.search(r'actorOps\.(?:setDirection|turnToDirection)\((\d+)\)',l)
            if q and cur in cos and cur in run: run[cur][1].append(3000+int(q.group(1)))
            q=re.search(r'actorOps\.set(Init|Stand|Walk|Talk)Frame\((.*?)\)',l)
            if q and cur in cos:
                for x in re.findall(r'\d+',q.group(2)): A[cos[cur]].add(int(x))
        for a in run:
            if run[a][1]: O[run[a][0]].append((n,run[a][1]))
    L=collections.defaultdict(set)
    for r,a,x,n in loose:
        for c in room.get((r,a),()):
            if x<1000: L[c].add(x)
    return A,O,L,loose,room
if __name__=='__main__':
    A,O,L,loose,room=parse(); pickle.dump((dict(A),dict(O),dict(L)),open('/home/claude/work/drawn/match/seq/anims.pkl','wb')); print(len(A),'costumes,',len(loose),'without one')
    for c in (34,53,58,60,71,77,117,126,151,153,154,155,170,171,172,173,178,190,199,201,204,214,229,261,262): print(c,sorted(A.get(c,())),'perhaps',sorted(L.get(c,set())-A.get(c,set())),[q for q in O.get(c,[])][:4])
