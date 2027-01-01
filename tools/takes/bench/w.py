"w.py name person fine step ... : films a small script. step: W:x,y[,run] | F:facing | T:seconds | S:seconds (speaks)"
import sys,subprocess,numpy as np,cv2,math,os
name,who,fine=sys.argv[1],['low','brink','maggie'].index(sys.argv[2]),float(sys.argv[3]); W,H=int(1500*fine/.75),int(620*fine/.75); W-=W%2; H-=H%2; ox,oy=W/2,H*.86; t=0.; x=y=0.; f=0.; K=[]
def put(goes=0,gx=None,gy=None,run=0,talk=0): K.append((t,x,y,f,goes,x if gx is None else gx,y if gy is None else gy,run,talk))
for q in sys.argv[4:]:
    k,_,a=q.partition(':'); a=a.split(',')
    if k=='F': f=float(a[0]); put()
    if k=='T': put(); t+=1000*float(a[0]); put()
    if k=='S': put(talk=1); t+=1000*float(a[0]); put()
    if k=='W':
        gx,gy=float(a[0]),float(a[1]); run=len(a)>2; dx,dz=(gx-x)*8,(gy-y)*8/.354; d=math.hypot(dx,dz); f=math.degrees(math.atan2(-dx,dz)); f=round(f/45)*45. if len(a)<4 else f; put(1,gx,gy,int(run)); t+=d/(1440 if run else 480)*1000; x,y=gx,gy; put(0)
p=subprocess.run(['./sim','../t',str(who),str(fine),'/tmp/%s.rgb'%name,str(W),str(H),str(ox),str(oy)],input='\n'.join(' '.join('%g'%v for v in k) for k in K),capture_output=True,text=True); print(p.stderr.strip()); open('/tmp/%s.log'%name,'w').write(p.stdout)
subprocess.run('ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s %dx%d -r 60 -i /tmp/%s.rgb -c:v libx264 -crf 12 -preset ultrafast -pix_fmt yuv444p /tmp/%s.mp4'%(W,H,name,name),shell=True,check=True); n=len(p.stdout.splitlines()); os.remove('/tmp/%s.rgb'%name); np.save('/tmp/%s.size.npy'%name,(n,H,W)); print(n,'pictures',W,H)
