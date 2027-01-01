"""parts.py recdir out.mp4 first last : the recorded scenes one after the other, close enough to see what the hands do, each with its number"""
import sys,os,glob,pickle,subprocess,cv2,numpy as np
import json
try: ENDS=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'ends.json')))
except Exception: ENDS={}
HOLDS={(99,6):.2,(117,6):.3,(117,3):.3} # he is in the air then, or gone
def region(q,W,H,least=205):
    k=H/200.; cx,cy=q['cam']; (x0,x1),(y0,y1)=q['x'],q['y']; l,r,t,d=q.get('ext') or (x0,x1,y0,y1); mid=lambda x:W/2+(x-cx)*k; top=cy-100; a,b=mid(min(x0-58,l-12)),mid(max(x1+58,r+12)); u,w=(min(y0-91,t-6)-top)*k,(max(y1+20,d+8)-top)*k
    n=max(least*k,b-a,(w-u)*16/9); n=min(n,W); h=n*9/16; X=min(max((a+b)/2-n/2,0),W-n); Y=min(max(w-h if w-u>=h-1 else (u+w)/2-h/2,0),H-h); return int(X)//2*2,int(Y)//2*2,int(n)//2*2,int(h)//2*2
def main(O,out,a,b):
    tmp=out+'.d'; os.makedirs(tmp,exist_ok=True); L=[]
    for f in sorted(glob.glob(O+'/*.pkl')):
        q=pickle.load(open(f,'rb'))
        if not a<=q['no']<=b or str(q['no']) in os.environ.get('SKIP','').split(','): continue
        m=f[:-4]+'.mp4'; v=cv2.VideoCapture(m); W,H=int(v.get(3)),int(v.get(4)); v.release()
        if not W: print('no film',m); continue
        x,y,n,h=region(q,W,H); o='%s/%03d.mp4'%(tmp,q['no']); L.append(o)
        if os.path.exists(o) and os.path.getmtime(o)>os.path.getmtime(m): continue
        t='%d'%q['no']; e=ENDS.get('%d_%d_%d'%(q['c'],q['a'],{(260,6):270}.get((q['c'],q['a']),180))); hold=HOLDS.get((q['c'],q['a']),.6)
        until=':end=%.3f'%(max(1.,e+hold)+.07) if e is not None else '' # not the whole time for which the last picture is held: the game goes on by then
        subprocess.run(['ffmpeg','-loglevel','error','-y','-r','30','-i',m,'-vf',"trim=start_frame=2%s,setpts=PTS-STARTPTS,crop=%d:%d:%d:%d,scale=1280:720:flags=lanczos,unsharp=5:5:0.5,drawbox=x=0:y=0:w=%d:h=70:color=black@0.55:t=fill,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='%s':x=20:y=13:fontsize=46:fontcolor=white,tpad=stop_mode=clone:stop_duration=0.35"%(until,n,h,x,y,40+30*len(t),t),'-r','30','-c:v','libx264','-crf','21','-preset','veryfast','-pix_fmt','yuv420p','-video_track_timescale','30000',o],check=True)
    open(tmp+'/list','w').write(''.join("file '%s'\n"%os.path.abspath(o) for o in L)); subprocess.run(['ffmpeg','-loglevel','error','-y','-f','concat','-safe','0','-i',tmp+'/list','-c','copy','-movflags','+faststart',out],check=True); print(out,len(L),'scenes',os.path.getsize(out)>>20,'MB')
if __name__=='__main__': main(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
