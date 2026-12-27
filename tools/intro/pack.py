"python pack.py OUT name:first=film.mp4 ...: the painted movies as AV1 in one file, see remaster_film.cpp"
import sys,struct,subprocess,os,cv2
out=sys.argv[1]; M=[]; Q=os.environ.get('Q','30'); P=os.environ.get('P','6')
for a in sys.argv[2:]:
    n,f=a.split('=',1); n,_,at0=n.partition(':'); at0=int(at0 or 0); t=f'/tmp/{n}.ivf'
    src=f"-f concat -safe 0 -i {f}" if f.endswith('.txt') else f"-i {f}"
    subprocess.run(f"ffmpeg -loglevel error -y {src} -vf scale=out_color_matrix=bt709:out_range=tv,format=yuv420p -c:v libsvtav1 -preset {P} -crf {Q} -g 60 -svtav1-params tune=0:enable-overlays=0:lp=2 {t}",shell=True,check=True)
    d=open(t,'rb').read(); w,h=struct.unpack_from('<HH',d,12); p=32; F=[]
    while p<len(d): z,=struct.unpack_from('<I',d,p); F.append(d[p+12:p+12+z]); p+=12+z
    key=[]
    for b in F: # a sequence header stands before every picture that needs no other
        q=0; k=False
        while q<len(b):
            t_=(b[q]>>3)&15; ext=(b[q]>>2)&1; has=(b[q]>>1)&1; r=q+1+ext; z=0; s=0
            if has:
                while True:
                    c=b[r]; r+=1; z|=(c&127)<<s; s+=7
                    if not c&128: break
            else: z=len(b)-r
            k|=t_==1; q=r+z
        key.append(k)
    print(n,w,h,len(F),'pictures',sum(key),'keys',len(d)//1024,'KB'); M.append((n,w,h,F,key,at0)); os.remove(t)
at=8+32*len(M); tables=[]; 
for m in M: tables.append(at); at+=4*(len(m[3])+1)
with open(out+'.new','wb') as o:
    o.write(b'DFL2'+struct.pack('<I',len(M)))
    for m,t in zip(M,tables): o.write(m[0].encode().ljust(16,b'\0')+struct.pack('<HHIII',m[1],m[2],m[5],len(m[3]),t))
    for n,w,h,F,key,_ in M:
        for b,k in zip(F,key): o.write(struct.pack('<I',at|(k<<31))); at+=len(b)
        o.write(struct.pack('<I',at))
    for m in M: o.write(b''.join(m[3]))
os.replace(out+'.new',out); print(at//1024,'KB')
