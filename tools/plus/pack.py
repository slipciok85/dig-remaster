# story.txt + recordings -> memory.dat, remaster_plus.inc, ../pl/plus_ui.txt
import json,struct,subprocess,sys,re,os
import numpy as np
sys.path.insert(0,'/home/claude/work/plus'); from parse import parse; from sfx import S,SR
P=parse(); C=json.load(open('/home/claude/work/plus/cuts.json')); who={i:w for e in P for (w,_,_),i in zip(e['lines'],e['ids'])}
ALIEN='highpass=f=70,asplit=3[a][b][c];[b]asetrate=44100*0.5,aresample=44100,atempo=2.0,volume=0.30[l];[c]aecho=0.8:0.5:37|61|113:0.35|0.28|0.2,volume=0.42[e];[a][l][e]amix=inputs=3:duration=first:normalize=0,'
def wav(pcm16):
    p=subprocess.run(['ffmpeg','-loglevel','error','-f','s16le','-ar',str(SR),'-ac','1','-i','-','-c:a','pcm_s16le','-bitexact','-f','wav','/tmp/x.wav','-y'],input=pcm16); return open('/tmp/x.wav','rb').read()
GHOST='asetrate=44100*1.10,aresample=44100,atempo=0.96,highpass=f=140,aecho=0.8:0.4:90|170:0.22|0.14,'
B={}
for i,w in who.items():
    if str(i) not in C: print('no recording yet',i,w) if i%20==0 else None; continue
    f,s,e=C[str(i)]; fl=(GHOST if w=='G' else ALIEN if w in 'KCOUW' else 'highpass=f=80,')+'loudnorm=I=-19:TP=-2:LRA=9,aresample=%d,aformat=sample_fmts=s16'%SR
    x=subprocess.run(['ffmpeg','-loglevel','error','-ss',str(s),'-t',str(e-s),'-i','/home/claude/work/plus/raw/%s.mp3'%f,'-filter_complex',fl,'-f','s16le','-ac','1','-'],capture_output=True); assert not x.stderr,x.stderr
    a=np.frombuffer(x.stdout,np.int16).astype(float); g=np.where(np.abs(a)>250)[0]; a=a[max(0,g[0]-1200):g[-1]+(9000 if w in 'KCGOUW' else 3600)]; n=min(400,len(a)); a[:n]*=np.linspace(0,1,n); a[-2400:]*=np.linspace(1,0,2400); B[i+800 if i>=205 else i+100 if i>=100 else i]=wav(a.astype(np.int16).tobytes())
for k,x in S.items(): B[k]=wav((np.clip(x,-1,1)*32000).astype(np.int16).tobytes())
B[300]=open('/home/claude/work/plus/figures2.bin','rb').read(); B[400]=open('/home/claude/work/plus/room.bin','rb').read()
for k in (121,122,123):
    f='/home/claude/work/nowa/place%d.bin'%k
    if os.path.exists(f): B[280+k]=open(f,'rb').read()
for k in range(500,505):
    f='/home/claude/work/plus/music/%d.wav'%k
    if os.path.exists(f): B[k]=open(f,'rb').read()
for k in list(range(601,610))+list(range(620,644)):
    B[k]=open('/home/claude/work/plus/sfx3/%d.wav'%k,'rb').read()
for k in [611,613,615,618]+list(range(650,657))+list(range(660,691))+[691,692]:
    B[k]=open('/home/claude/work/plus/sfx4/%d.wav'%k,'rb').read()
for k in list(range(700,713))+list(range(714,718)):
    B[k]=open('/home/claude/work/plus/sfx5/%d.wav'%k,'rb').read()
for f in __import__('glob').glob('/home/claude/work/plus/sfx[67]/*.wav'): B[int(os.path.basename(f)[:-4])]=open(f,'rb').read() # animals, spirits, the sphere
for k in range(310,316): # the older portraits of the Cocytans, where the newer ones are missing
    f='/home/claude/work/plus/faces/%d.bin'%k
    if os.path.exists(f) and not os.path.exists('/home/claude/work/portraits/%d.bin'%(k+12)): B[k]=open(f,'rb').read()
for k in range(316,335): # 328 to 331: how the handheld computer sees the crew, tablet/make.py
    f='/home/claude/work/%s/%d.bin'%('portraits' if k<328 or k>331 else 'tablet',k)
    if os.path.exists(f): B[k]=open(f,'rb').read()
from concurrent.futures import ThreadPoolExecutor
def ogg(kv): # everything that sounds, as Ogg Vorbis
    k,v=kv
    if v[:4]!=b'RIFF': return k,v
    q='5' if 500<=k<505 else '4'; p=subprocess.run(['ffmpeg','-loglevel','error','-i','-','-map_metadata','-1','-c:a','libvorbis','-q:a',q,'-serial_offset','1','-bitexact','-f','ogg','-'],input=v,capture_output=True); assert p.stdout[:4]==b'OggS',(k,p.stderr); return k,p.stdout
with ThreadPoolExecutor(2) as ex: B=dict(ex.map(ogg,sorted(B.items())))
off=8+12*len(B); idx=b''; dat=b''
for k in sorted(B): idx+=struct.pack('<III',k,off+len(dat),len(B[k])); dat+=B[k]
open('/home/claude/src/scummvm/dists/engine-data/memory.new','wb').write(b'DRM1'+struct.pack('<I',len(B))+idx+dat); print(len(B),'sounds',(off+len(dat))//1024,'KB')
