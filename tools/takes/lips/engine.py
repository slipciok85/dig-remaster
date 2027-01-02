"draws people with the real module of the game: show([(take,number,mouth,lids,mirrored,fine),...]) -> RGBA pictures and where he stands in them"
import subprocess,numpy as np
def show(L,data='/dev/shm/m/data'):
    p=subprocess.run(['/home/claude/work/harness/people',data],input='\n'.join('%d %d %d %d %d %g'%tuple(l) for l in L).encode(),capture_output=True); b=p.stdout; o=0; R=[]
    for _ in L:
        w,h,x,y=np.frombuffer(b,'<f4',4,o); o+=16; w,h=int(w),int(h); R.append((np.frombuffer(b,np.uint8,w*h*4,o).reshape(h,w,4),x,y)); o+=w*h*4
    print(p.stderr.decode()[-300:].strip()); return R
