"""avsheet.py out.jpg clip [from to] [step] [scale]: the drawings as the game gets them"""
import sys,subprocess,numpy as np,cv2
out,c=sys.argv[1:3]; f='/home/claude/work/drawn/av1/%s%s.ivf'%('' if c.startswith(('act.','low_','brink_','mag_')) and False else 'act.',c)
w,h=[int(v) for v in subprocess.run(['ffprobe','-v','error','-show_entries','stream=width,height','-of','csv=p=0',f],capture_output=True,text=True).stdout.strip().split(',')[:2]]
F=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout,np.uint8).reshape(-1,h,w,3); H=h//2; n=len(F)
a,b=(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else (0,n-1); st=int(sys.argv[5]) if len(sys.argv)>5 else 1; k=float(sys.argv[6]) if len(sys.argv)>6 else .3; T=[]
for i in range(a,min(b,n-1)+1,st):
    q=F[i]; al=q[H:,:,:1].astype(np.float32)/255; o=(q[:H].astype(np.float32)*al+np.float32((96,82,80))*(1-al)).clip(0,255).astype(np.uint8); o=cv2.resize(o,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); cv2.putText(o,str(i),(2,11),0,.36,(255,255,255),1); T.append(o)
m=max(1,1900//T[0].shape[1]); T+=[T[0]*0]*(-len(T)%m); cv2.imwrite(out,np.vstack([np.hstack(T[i:i+m]) for i in range(0,len(T),m)])[...,::-1],[1,88]); print(n,'drawings',w,H)
