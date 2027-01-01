import sys,subprocess,os,collections; sys.path[:0]=['/home/claude/work/crew']
import crew
exe,out=sys.argv[1:3]
env=dict(os.environ,DISPLAY=':11',CREWTEST='/tmp/manyways.txt',CREWOUT=out,CREWCELLS='1',SDL_AUDIODRIVER='dummy',GALLIVM_PERF='nopt'); subprocess.run(['bash','/home/claude/src/x11.sh'])
subprocess.run('../../src/b-linux/%s -c /home/claude/work/play/f/now.ini --extrapath=/home/claude/work/testdata --themepath=/home/claude/work/testdata dig > /tmp/inout.log 2>&1'%exe,shell=True,cwd='/home/claude/work/crew',env=env)
C=collections.Counter(); E=[]
for name,F in crew.scenes(out):
    S=[]
    for t,B in F:
        for b in B[:1]:
            k=(b['kind'],b['take'],b['mirrored'])
            if not S or S[-1][0]!=k: S.append((k,t))
    for a,b in zip(S,S[1:]):
        if a[0][0] in (11,13) and b[0][0] in (12,14): C['in and out']+=1; E.append((name,a,b))
    C['whole']+=sum(a[0][0] in (9,10) for a in S); C['stops']+=sum(a[0][0] in (7,8) for a in S); C['scenes']+=1
print(exe,dict(C)); print(*E[:40],sep='\n')
