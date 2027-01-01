"the pieces with the arm without a hand that are older than their film: made again"
import sys,os,glob,subprocess
sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']; os.chdir('/home/claude/work/drawn'); sys.argv=['stump.py','none']
import stump
L=[]
for f in stump.names():
    n=os.path.basename(f)[:-4]; o=[stump.AV+'stump.%s.%d.ivf'%(n,k) for k in (0,1)]
    if any(not os.path.exists(q) or os.path.getmtime(q)<os.path.getmtime(f) for q in o): L.append(n)
print(len(L),L,flush=True)
if L: sys.exit(subprocess.run([sys.executable,'stump.py','make']+['^%s$'%n.replace('.','\\.') for n in L]).returncode)
